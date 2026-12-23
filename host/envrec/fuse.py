"""The simple method: fuses the depth images into one solid surface, without any training.

  1. every depth image of the recording is aligned to the surface built so far, starting from the
     robot's pose (point to surface distance, so it needs no texture, unlike COLMAP)
  2. all of them are averaged in a truncated signed distance volume (TSDF)
  3. the surface gets its colour from the sharpest, closest keyframes that really see it
  4. each surface point becomes a small, flat, opaque splat: same files and viewer as the
     trained models

Compared to training: minutes instead of an hour, solid from every side, works with few or
blurred photos. But the detail is limited to the voxel size, there are no reflections, and what
the depth camera can't measure (windows, mirrors, black or far away things) is missing.
"""

import json
import logging
from pathlib import Path
import time
from typing import Dict, List

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .bagdata import MIN_GAP, Extractor, open_bag, stamp_of
from .geometry import invert, rotation_angle

LOG = logging.getLogger('envrec.fuse')
SH_C0 = 0.28209479177387814


class Volume:
    """Dense TSDF on the GPU. Index order x, y, z; distances in units of the truncation."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, voxel: float, trunc: float, device='cuda'):
        self.lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.dims = [int(n) for n in np.ceil((np.asarray(hi) - lo) / voxel)]
        self.voxel, self.trunc, self.device = voxel, trunc, device
        self.sdf = torch.ones(self.dims, device=device)
        self.weight = torch.zeros(self.dims, device=device)

    def integrate(self, depth: torch.Tensor, K: np.ndarray, T: np.ndarray, reach: float):
        """depth [H,W] in metres (0 = none), T camera to world."""
        h, w = depth.shape
        # voxels in the box around the camera's view
        corners = np.array([[0, 0, 0]] + [[(u - K[0, 2]) / K[0, 0] * reach,
                                          (v - K[1, 2]) / K[1, 1] * reach, reach]
                                         for u in (0, w) for v in (0, h)])
        world = corners @ T[:3, :3].T + T[:3, 3]
        lo = self.lo.cpu().numpy()
        a = np.clip(np.floor((world.min(0) - lo) / self.voxel), 0, self.dims).astype(int)
        b = np.clip(np.ceil((world.max(0) - lo) / self.voxel), 0, self.dims).astype(int)
        if np.any(b <= a):
            return
        W = torch.tensor(invert(T), dtype=torch.float32, device=self.device)
        axis = [self.lo[k] + (torch.arange(a[k], b[k], device=self.device) + 0.5) * self.voxel
                for k in range(3)]
        for x0 in range(0, len(axis[0]), 64):  # slabs keep the GPU memory small
            xs = axis[0][x0:x0 + 64]
            p = [W[r, 0] * xs[:, None, None] + W[r, 1] * axis[1][None, :, None]
                 + W[r, 2] * axis[2][None, None, :] + W[r, 3] for r in range(3)]
            z = p[2].clamp(min=1e-3)
            u = (p[0] / z * K[0, 0] + K[0, 2]).round().long()
            v = (p[1] / z * K[1, 1] + K[1, 2]).round().long()
            ok = (p[2] > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            d = torch.where(ok, depth[v.clamp(0, h - 1), u.clamp(0, w - 1)], torch.zeros_like(z))
            sd = (d - p[2]) / self.trunc
            ok = (d > 0) & (sd > -1)
            # stereo depth noise grows with the square of the distance
            wn = torch.where(ok, 1.0 / d.clamp(min=0.5) ** 2, torch.zeros_like(d))
            part = np.s_[a[0] + x0:a[0] + x0 + len(xs), a[1]:b[1], a[2]:b[2]]
            total = self.weight[part] + wn
            self.sdf[part] = torch.where(ok, (self.sdf[part] * self.weight[part]
                                              + sd.clamp(max=1) * wn) / total.clamp(min=1e-9),
                                         self.sdf[part])
            self.weight[part] = total

    def _sample(self, grid: torch.Tensor, p: torch.Tensor, mode='bilinear') -> torch.Tensor:
        size = torch.tensor(self.dims, device=self.device)
        g = ((p - self.lo) / self.voxel / size * 2 - 1).flip(-1)[None, None, None]
        return F.grid_sample(grid[None, None], g, mode=mode, align_corners=False)[0, 0, 0, 0]

    def distance(self, p: torch.Tensor):
        """Signed distance in metres, unit gradient and validity at world points [N,3]."""
        s = self._sample(self.sdf, p)
        seen = self._sample(self.weight, p, 'nearest') > 0
        grad = []
        for k in range(3):
            e = torch.zeros(3, device=self.device)
            e[k] = self.voxel
            grad.append(self._sample(self.sdf, p + e) - self._sample(self.sdf, p - e))
        n = torch.stack(grad, -1)
        length = n.norm(dim=-1)
        ok = seen & (s.abs() < 0.95) & (length > 1e-3)
        return s * self.trunc, n / length.clamp(min=1e-6)[:, None], ok

    def surface(self, min_weight: float):
        """One point per voxel cell the surface passes through (surface nets), with normals."""
        inside = self.sdf < 0
        good = self.weight >= min_weight
        nx, ny, nz = self.dims
        mixed = torch.zeros((nx - 1, ny - 1, nz - 1), dtype=torch.uint8, device=self.device)
        valid = torch.ones_like(mixed, dtype=torch.bool)
        corner = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        for i, j, k in corner:
            s = np.s_[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k]
            mixed += inside[s]
            valid &= good[s]
        cells = torch.nonzero(valid & (mixed > 0) & (mixed < 8))
        del mixed, valid, inside, good
        c = torch.tensor(corner, device=self.device)
        idx = cells[:, None] + c[None]
        val = self.sdf[idx[..., 0], idx[..., 1], idx[..., 2]]
        total = torch.zeros(len(cells), 3, device=self.device)
        count = torch.zeros(len(cells), device=self.device)
        for m in range(8):
            for n in range(m + 1, 8):
                if sum(abs(a - b) for a, b in zip(corner[m], corner[n])) != 1:
                    continue
                cross = (val[:, m] < 0) != (val[:, n] < 0)
                t = torch.where(cross, val[:, m] / (val[:, m] - val[:, n]), torch.zeros_like(count))
                total += (c[m] + t[:, None] * (c[n] - c[m])) * cross[:, None]
                count += cross
        p = self.lo + (cells + 0.5 + total / count[:, None]) * self.voxel
        _, normal, ok = self.distance(p)
        return p[ok], normal[ok], cells[ok]


def read_depth(ex: Extractor, max_speed_deg: float) -> List[Dict]:
    """All usable depth images with the robot's camera pose."""
    frames, fast, last = [], 0, -np.inf
    with open_bag(ex.bag) as reader:
        conns = [c for c in reader.connections if c.topic == ex.depth_topic]
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            stamp = stamp_of(msg)
            if 0 <= stamp - last < MIN_GAP:
                continue
            last = stamp
            T = ex.camera_pose(msg.header.frame_id, stamp)
            a = ex.camera_pose(msg.header.frame_id, stamp - 0.05)
            b = ex.camera_pose(msg.header.frame_id, stamp + 0.05)
            depth = ex.decode_depth(msg)
            if T is None or depth is None:
                continue
            if a is not None and b is not None \
                    and np.degrees(rotation_angle(a[:3, :3].T @ b[:3, :3])) / 0.1 > max_speed_deg:
                fast += 1
                continue
            depth = np.where((depth > 0.2) & (depth < ex.max_depth), depth, 0).astype(np.float32)
            # pixels on depth edges float between front and back: drop them
            near = cv2.erode(np.where(depth > 0, depth, 99).astype(np.float32), np.ones((3, 3)))
            far = cv2.dilate(depth, np.ones((3, 3)))
            depth[far - near > 0.04 + 0.04 * depth] = 0
            frames.append({'stamp': stamp, 'depth': depth, 'robot': T, 'T': T.copy()})
    LOG.info('%d depth images, %d left out because the robot turned faster than %.0f deg/s',
             len(frames), fast, max_speed_deg)
    if len(frames) < 10:
        raise RuntimeError('Not enough depth images in the recording')
    return frames


def points(depth: np.ndarray, K: np.ndarray, step: int) -> np.ndarray:
    v, u = np.mgrid[step // 2:depth.shape[0]:step, step // 2:depth.shape[1]:step]
    z = depth[v, u]
    ok = z > 0
    return np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok],
                     z[ok]], 1)


def align(vol: Volume, pts: np.ndarray, T: np.ndarray, robot: np.ndarray, hold: float,
          iterations: int = 12):
    """Moves the camera so its points lie on the surface; a pull to the robot's pose holds the
    directions the surface leaves open (e.g. along a bare wall). Returns pose, median error."""
    if len(pts) < 500:
        return T, None
    p = torch.tensor(pts, dtype=torch.float32, device=vol.device)
    T = T.copy()
    err = None
    for _ in range(iterations):
        Tt = torch.tensor(T, dtype=torch.float32, device=vol.device)
        q = p @ Tt[:3, :3].T
        r, n, ok = vol.distance(q + Tt[:3, 3])
        if ok.sum() < max(300, 0.25 * len(p)):
            return T, None
        q, r, n = q[ok], r[ok], n[ok]
        err = float(r.abs().median())
        J = torch.cat([n, torch.cross(q, n, dim=1)], 1)
        w = 1.0 / (1.0 + (r / 0.02) ** 2)
        A = ((J * w[:, None]).T @ J / len(r)).double().cpu().numpy()
        g = ((J * w[:, None]).T @ r / len(r)).double().cpu().numpy()
        off = np.concatenate([T[:3, 3] - robot[:3, 3],
                              cv2.Rodrigues(T[:3, :3] @ robot[:3, :3].T)[0].ravel()])
        pull = hold * np.array([1.0] * 3 + [5.0] * 3)
        x = -np.linalg.solve(A + np.diag(pull), g + pull * off)
        T[:3, :3] = cv2.Rodrigues(x[3:])[0] @ T[:3, :3]
        T[:3, 3] += x[:3]
        if np.abs(x).max() < 1e-4:
            break
    return T, err


def track(frames: List[Dict], K: np.ndarray, lo, hi, reach: float, passes: int = 2,
          hold: float = 0.1, max_shift: float = 0.15, max_turn: float = 5.0):
    """Corrects the robot's poses: first in order against the growing surface, then every image
    again against the complete one. Images that don't fit keep the robot's pose."""
    voxel, trunc = 0.02, 0.10
    for f in frames:
        f['ok'] = True
        f['pts'] = points(f['depth'], K, 8)
    vol = None
    for k in range(passes + 1):
        old = vol
        vol = Volume(lo, hi, voxel, trunc)
        correction, errors, lost = np.eye(4), [], 0
        for i, f in enumerate(frames):
            start = correction @ f['robot'] if k == 0 else f['T']
            if k or i:
                T, err = align(old or vol, f['pts'], start, f['robot'], hold)
                shift = np.linalg.norm(T[:3, 3] - f['robot'][:3, 3])
                turn = np.degrees(rotation_angle(T[:3, :3] @ f['robot'][:3, :3].T))
                f['ok'] = err is not None and err < 0.03 and shift < max_shift and turn < max_turn
                if f['ok']:
                    f['T'] = T
                    correction = T @ invert(f['robot'])
                    errors.append(err)
                else:
                    f['T'], correction = f['robot'], np.eye(4)
                    lost += 1
            vol.integrate(torch.tensor(f['depth'], device='cuda'), K, f['T'], reach)
        LOG.info('Alignment pass %d: median distance to the surface %.1f mm, %d of %d images '
                 'not aligned', k + 1, 1000 * np.median(errors) if errors else -1, lost, len(frames))
    moved = [np.linalg.norm(f['T'][:3, 3] - f['robot'][:3, 3]) for f in frames]
    LOG.info("Correction of the robot's position: median %.1f cm, max %.1f cm",
             100 * np.median(moved), 100 * np.max(moved))
    return frames


def drop_small(cells: np.ndarray, min_cells: int) -> np.ndarray:
    """Mask of the surface cells that belong to a connected piece of at least min_cells."""
    pairs = cKDTree(cells).query_pairs(1.8, output_type='ndarray')
    n = len(cells)
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return np.bincount(label)[label] >= min_cells


def make_splats(p: np.ndarray, n: np.ndarray, rgb: np.ndarray, voxel: float) -> Dict[str, np.ndarray]:
    """Flat discs on the surface. Quaternion (w x y z) turns the disc's z axis onto the normal."""
    q = np.stack([1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))], 1)
    flip = n[:, 2] < -0.9999
    q[flip] = [0, 1, 0, 0]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return {'means': p.astype(np.float32), 'quats': q.astype(np.float32),
            'scales': np.log(np.tile([0.62 * voxel, 0.62 * voxel, 0.12 * voxel], (len(p), 1))
                             ).astype(np.float32),
            'opacities': np.full(len(p), 4.0, np.float32),
            'sh0': ((rgb - 0.5) / SH_C0).astype(np.float32)[:, None],
            'shN': np.zeros((len(p), 0, 3), np.float32)}


def render(splats: Dict[str, np.ndarray], T: np.ndarray, K: np.ndarray, w: int, h: int):
    """Colour [H,W,3] 0..1 and depth [H,W] (0 = nothing there)."""
    from gsplat import rasterization
    t = {k: torch.as_tensor(v, device='cuda') for k, v in splats.items()}
    out, alpha, _ = rasterization(
        t['means'], t['quats'], t['scales'].exp(), t['opacities'].sigmoid(), t['sh0'],
        torch.tensor(invert(T), dtype=torch.float32, device='cuda')[None],
        torch.tensor(K, dtype=torch.float32, device='cuda')[None], w, h, sh_degree=0,
        near_plane=0.05, packed=False, render_mode='RGB+ED')
    return out[0, ..., :3].clamp(0, 1), torch.where(alpha[0, ..., 0] > 0.5, out[0, ..., 3], 0)


def colorize(dataset: Path, meta: Dict, poses: List[np.ndarray], p: np.ndarray, n: np.ndarray,
             voxel: float, best: int = 4):
    """Blends the best few keyframes per point: sharp, close, seen from the front, not hidden.
    Returns colours and a mask of the points that any keyframe sees."""
    cam = meta['camera']
    w, h = cam['width'], cam['height']
    K = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]])
    K2 = K.copy()
    K2[:2] /= 2
    shape = make_splats(p, n, np.full((len(p), 3), 0.5), voxel)
    pt = torch.tensor(p, dtype=torch.float32, device='cuda')
    nt = torch.tensor(n, dtype=torch.float32, device='cuda')
    score = torch.zeros(len(p), best, device='cuda')
    color = torch.zeros(len(p), best, 3, device='cuda')
    source = torch.zeros(len(p), best, dtype=torch.long, device='cuda')
    sharp = np.array([f['sharpness'] for f in meta['frames']])
    ref = np.median(sharp)
    for i, (f, T) in enumerate(zip(meta['frames'], poses)):
        if T is None:
            continue
        _, zmap = render(shape, T, K2, w // 2, h // 2)
        W = torch.tensor(invert(T), dtype=torch.float32, device='cuda')
        q = pt @ W[:3, :3].T + W[:3, 3]
        z = q[:, 2].clamp(min=1e-3)
        u, v = q[:, 0] / z * K[0, 0] + K[0, 2], q[:, 1] / z * K[1, 1] + K[1, 2]
        ok = (q[:, 2] > 0.15) & (u > 8) & (u < w - 8) & (v > 8) & (v < h - 8)
        zs = zmap[(v / 2).long().clamp(0, h // 2 - 1), (u / 2).long().clamp(0, w // 2 - 1)]
        view = torch.tensor(T[:3, 3], dtype=torch.float32, device='cuda') - pt
        cos = (F.normalize(view, dim=1) * nt).sum(1)
        ok &= ((z - zs).abs() < 0.03 + 0.01 * z) & (cos > 0.05)
        s = torch.where(ok, min(sharp[i] / ref, 2.0) ** 2 * cos.clamp(min=0) / z.clamp(min=0.5),
                        torch.zeros_like(z))
        img = cv2.imread(str(dataset / 'images' / f'{f["name"]}.jpg'))[..., ::-1].copy()
        img = torch.tensor(img, device='cuda').permute(2, 0, 1)[None].float() / 255
        grid = torch.stack([(u + 0.5) / w * 2 - 1, (v + 0.5) / h * 2 - 1], 1)[None, None]
        c = F.grid_sample(img, grid, align_corners=False)[0, :, 0].T
        low, slot = score.min(1)
        put = torch.nonzero(s > low)[:, 0]
        score[put, slot[put]] = s[put]
        color[put, slot[put]] = c[put]
        source[put, slot[put]] = i
    # the camera's auto exposure differs per image: one brightness per image that makes the
    # images agree where they overlap
    gain = torch.ones(len(poses), device='cuda')
    seen = score > 0
    weight = (score / score.max(1, keepdim=True).values.clamp(min=1e-9)) ** 3 * seen
    grey = color.mean(-1)
    usable = seen & (grey > 0.04) & (grey < 0.95)
    for _ in range(20):
        mean = (grey * gain[source] * weight).sum(1) / weight.sum(1).clamp(min=1e-9)
        ratio = (mean[:, None] / grey.clamp(min=0.01))
        for i in range(len(poses)):
            m = usable & (source == i)
            if m.sum() > 200:
                gain[i] = ratio[m].median().clamp(0.4, 2.5)
        gain /= gain.median()
    rgb = (color * gain[source][..., None] * weight[..., None]).sum(1)
    rgb = (rgb / weight.sum(1).clamp(min=1e-9)[:, None]).clamp(0, 1)
    return rgb.cpu().numpy(), seen.any(1).cpu().numpy()


def fuse(bag: Path, dataset: Path, model: Path, voxel: float = 0.01, max_splats: int = 1_000_000,
         max_depth: float = 4.0, max_speed_deg: float = 45.0) -> Dict:
    """Writes model/scene.ply and preview.jpg. Returns the splats and what meta.json needs."""
    from .export import write_ply
    t0 = time.time()
    meta = json.loads((dataset / 'frames.json').read_text())
    ex = Extractor(bag, dataset, max_depth=max_depth)
    ex.scan()
    if not ex.depth_topic or ex.depth_info is None:
        raise RuntimeError('The recording has no depth images: use the splat method')
    K = np.array(ex.depth_info.k, float).reshape(3, 3)
    frames = read_depth(ex, max_speed_deg)

    cloud = np.concatenate([points(f['depth'], K, 16) @ f['robot'][:3, :3].T + f['robot'][:3, 3]
                            for f in frames])
    lo = np.percentile(cloud, 0.2, axis=0) - 0.3
    hi = np.percentile(cloud, 99.8, axis=0) + 0.3
    LOG.info('Scanned space: %.1f x %.1f x %.1f m', *(hi - lo))
    frames = track(frames, K, lo, hi, max_depth)
    torch.cuda.empty_cache()

    room = float(np.prod(hi - lo))
    voxel = max(voxel, (room / 350e6) ** (1 / 3))  # two floats per voxel: at most ~2.8 GB
    while True:
        vol = Volume(lo, hi, voxel, max(4 * voxel, 0.04))
        for f in frames:
            vol.integrate(torch.tensor(f['depth'], device='cuda'), K, f['T'], max_depth)
        p, n, cells = (x.cpu().numpy() for x in vol.surface(min_weight=0.4))
        del vol
        torch.cuda.empty_cache()
        keep = drop_small(cells, int(0.01 / voxel ** 2))  # pieces under about 10 x 10 cm
        p, n = p[keep], n[keep]
        LOG.info('Surface at %.1f mm: %d points (%d loose ones dropped)', 1000 * voxel, len(p),
                 (~keep).sum())
        if len(p) <= max_splats:
            break
        voxel *= max(1.05, (len(p) / max_splats) ** 0.5 * 1.01)

    # keyframes get the correction of the depth image next to them
    stamps = np.array([f['stamp'] for f in frames])
    poses = []
    for kf in meta['frames']:
        j = int(np.argmin(np.abs(stamps - kf['stamp'])))
        near = abs(stamps[j] - kf['stamp']) < 1.0
        poses.append(frames[j]['T'] @ invert(frames[j]['robot']) @ np.array(kf['T_world_cam'])
                     if near else None)
    rgb, seen = colorize(dataset, meta, poses, p, n, voxel)
    # small gaps between the photos take the colour next to them, the rest is left out
    dist, j = cKDTree(p[seen]).query(p, distance_upper_bound=0.10)
    keep = np.isfinite(dist)
    rgb = rgb[seen][np.minimum(j, seen.sum() - 1)]
    LOG.info('Colour: %d of %d keyframes used, %.0f%% of the surface seen, %.0f%% left out',
             sum(T is not None for T in poses), len(poses), 100 * seen.mean(), 100 * (~keep).mean())
    p, n, rgb = p[keep], n[keep], rgb[keep]
    splats = make_splats(p, n, rgb, voxel)
    model.mkdir(parents=True, exist_ok=True)
    write_ply(model / 'scene.ply', splats)

    used = [T for T in poses if T is not None]
    cam = meta['camera']
    Kc = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]])
    img, _ = render(splats, used[len(used) // 2], Kc, cam['width'], cam['height'])
    cv2.imwrite(str(model / 'preview.jpg'), (img.cpu().numpy() * 255).astype(np.uint8)[..., ::-1])
    LOG.info('Fusion took %.1f min', (time.time() - t0) / 60)
    return {'splats': splats, 'poses': used, 'voxel': voxel, 'depth_images': len(frames),
            'minutes': (time.time() - t0) / 60}
