"""The measured points and nothing else: one large coloured point cloud on a consistent path.

  1. offline SLAM over the whole recording (slam.py), so loop closures also correct the past
  2. every depth image is placed with its corrected pose and coloured by the photo taken with it
  3. the points of all images are averaged per small voxel; depth noise is reduced by moving each
     point onto the average surface (TSDF) next to it; nothing is filled in or smoothed over
  4. points that few images saw, or that later images look straight through (people, moved
     things), are dropped
Files: cloud.ply (plain x y z r g b, opens in CloudCompare, MeshLab, Open3D) and the same points
as small round splats for the 3D Scans tab.
"""

import json
import logging
from pathlib import Path
import time
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import slam
from .bagdata import Extractor
from .fuse import SH_C0, Volume, render
from .geometry import invert

LOG = logging.getLogger('envrec.cloud')


def usable(depth: np.ndarray, max_depth: float) -> np.ndarray:
    """Drops far pixels and those on depth edges, which float between front and back."""
    d = np.where((depth > 0.2) & (depth < max_depth), depth, 0).astype(np.float32)
    near = cv2.erode(np.where(d > 0, d, 99).astype(np.float32), np.ones((3, 3)))
    far = cv2.dilate(d, np.ones((3, 3)))
    d[far - near > 0.04 + 0.04 * d] = 0
    return d


def write_points(path: Path, p: np.ndarray, rgb: np.ndarray):
    data = np.empty(len(p), [('p', '<f4', 3), ('c', 'u1', 3)])
    data['p'], data['c'] = p, np.round(rgb * 255).clip(0, 255)
    head = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(p)
            + ''.join(f'property float {a}\n' for a in 'xyz')
            + ''.join(f'property uchar {a}\n' for a in ('red', 'green', 'blue')) + 'end_header\n')
    path.write_bytes(head.encode() + data.tobytes())


class Grid:
    """Voxel index of world points, and sums per voxel, on the GPU."""

    def __init__(self, lo, hi, voxel):
        self.lo = torch.tensor(lo, dtype=torch.float32, device='cuda')
        self.dims = [int(x) for x in np.ceil((hi - lo) / voxel)]
        self.voxel, self.n = voxel, int(np.prod([int(x) for x in np.ceil((hi - lo) / voxel)]))

    def index(self, p):
        q = ((p - self.lo) / self.voxel).floor().long()
        ok = ((q >= 0) & (q < torch.tensor(self.dims, device='cuda'))).all(1)
        return (q[:, 0] * self.dims[1] + q[:, 1]) * self.dims[2] + q[:, 2], ok


def build(bag: Path, dataset: Path, model: Path, voxel: float = 0.01, max_splats: int = 1_000_000,
          max_depth: float = 4.0, max_speed_deg: float = 45.0, min_images: int = 3) -> Dict:
    t0 = time.time()
    ex = Extractor(bag, dataset, max_depth=max_depth)
    ex.scan()
    if not ex.depth_topic or ex.depth_info is None:
        raise RuntimeError('The recording has no depth images')
    K = np.array(ex.depth_info.k, float).reshape(3, 3)
    nodes = slam.load(ex)
    poses = slam.robot_trajectory(ex, nodes)
    if poses is None:
        LOG.info("No trajectory of the robot's SLAM in this recording: closing loops with the photos")
        poses = slam.optimize(nodes, slam.find_edges(ex, nodes, K))
    # the whole smooth path, also where the images are not used for the cloud
    path = [{'stamp': n['stamp'], 'T_map_depth': np.round(T, 5).tolist()} for n, T in zip(nodes, poses)]
    keep = [i for i, n in enumerate(nodes) if n['speed'] <= max_speed_deg]
    LOG.info('%d of %d depth images used (the others: robot turned faster than %.0f deg/s)',
             len(keep), len(nodes), max_speed_deg)
    nodes, poses = [nodes[i] for i in keep], poses[keep]
    for n in nodes:
        n['depth'] = usable(n['depth'], max_depth)
    model.mkdir(parents=True, exist_ok=True)

    h, w = nodes[0]['depth'].shape
    v, u = torch.meshgrid(torch.arange(h, device='cuda'), torch.arange(w, device='cuda'),
                          indexing='ij')
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)],
                      -1).float()

    def world(k, step=1):
        d = torch.tensor(nodes[k]['depth'][::step, ::step], device='cuda')
        m = d > 0
        q = ray[::step, ::step][m] * d[m][:, None]
        T = torch.tensor(poses[k], dtype=torch.float32, device='cuda')
        return q, q @ T[:3, :3].T + T[:3, 3], d[m]

    some = torch.cat([world(k, 16)[1] for k in range(len(nodes))]).cpu().numpy()
    lo, hi = np.percentile(some, 0.2, axis=0) - 0.2, np.percentile(some, 99.8, axis=0) + 0.2
    LOG.info('Scanned space: %.1f x %.1f x %.1f m', *(hi - lo))
    voxel = max(voxel, (float(np.prod(hi - lo)) / 200e6) ** (1 / 3))
    surface = Volume(lo, hi, max(0.02, voxel), max(0.08, 4 * voxel))
    for n, T in zip(nodes, poses):
        surface.integrate(torch.tensor(n['depth'], device='cuda'), K, T, max_depth)

    W, H = ex.size
    ref = np.median([n['sharp'] for n in nodes])

    def colored(k):
        """Points of one image on the average surface, their colour and its weight (0: outside
        the photo, which sees less than the depth camera)."""
        q, p, d = world(k)
        s, g, ok = surface.distance(p)
        # only along the normal and only as far as the depth noise explains
        ok &= s.abs() < 0.015 + 0.006 * d ** 2
        q, p, d = q[ok], (p - s[:, None] * g)[ok], d[ok]
        C = torch.tensor(invert(nodes[k]['T_d_c']), dtype=torch.float32, device='cuda')
        c = q @ C[:3, :3].T + C[:3, 3]
        x = c[:, 0] / c[:, 2] * ex.K[0, 0] + ex.K[0, 2]
        y = c[:, 1] / c[:, 2] * ex.K[1, 1] + ex.K[1, 2]
        img = torch.tensor(slam.photo(ex, nodes[k])[..., ::-1].copy(), device='cuda')
        uv = torch.stack([(x + 0.5) / W * 2 - 1, (y + 0.5) / H * 2 - 1], 1)[None, None]
        rgb = F.grid_sample(img.permute(2, 0, 1)[None].float() / 255, uv,
                            align_corners=False)[0, :, 0].T
        inside = (x > 4) & (x < W - 4) & (y > 4) & (y < H - 4)
        weight = inside * min(nodes[k]['sharp'] / ref, 3.0) ** 2 / d.clamp(min=0.5) ** 2
        return p, d, rgb, weight

    # auto exposure: one brightness per photo, so that photos agree about the same 6 cm voxel
    coarse = Grid(lo, hi, 0.06)
    seen = []
    for k in range(0, len(nodes)):
        p, _, rgb, cw = colored(k)
        i, ok = coarse.index(p)
        grey = rgb.mean(1)
        ok &= (cw > 0) & (grey > 0.04) & (grey < 0.93)
        a, inv = i[ok].unique(return_inverse=True)
        cnt = torch.bincount(inv).float()
        g = torch.bincount(inv, grey[ok]) / cnt
        big = cnt > 20
        seen.append((a[big], g[big].log(), torch.full((int(big.sum()),), k, device='cuda')))
    cell, logg, img = (torch.cat(x) for x in zip(*seen))
    cell = cell.unique(return_inverse=True)[1]
    gain = torch.zeros(len(nodes), device='cuda')
    count = torch.bincount(cell).float()
    per = torch.bincount(img, minlength=len(nodes)).float()
    for _ in range(100):
        mean = torch.bincount(cell, logg + gain[img]) / count
        gain = (torch.bincount(img, mean[cell] - logg, minlength=len(nodes)) / (per + 20)).clamp(-.9, .9)
        gain -= gain.median()

    grid = Grid(lo, hi, voxel)
    zero = lambda *s: torch.zeros(*s, device='cuda')  # noqa: E731
    pos, wp, col, wc = zero(grid.n, 3), zero(grid.n), zero(grid.n, 3), zero(grid.n)
    images = torch.zeros(grid.n, dtype=torch.int16, device='cuda')
    for k in range(len(nodes)):
        p, d, rgb, cw = colored(k)
        i, ok = grid.index(p)
        i, p, d, rgb, cw = i[ok], p[ok], d[ok], rgb[ok] * gain[k].exp(), cw[ok]
        a = 1 / d.clamp(min=0.5) ** 2
        pos.index_add_(0, i, (p - grid.lo) * a[:, None])
        wp.index_add_(0, i, a)
        col.index_add_(0, i, rgb * cw[:, None])
        wc.index_add_(0, i, cw)
        images[i.unique()] += 1
    full = torch.nonzero(images >= min_images)[:, 0]
    measured = len(full)
    p = pos[full] / wp[full, None] + grid.lo
    has = wc[full] > 0
    rgb = (col[full] / wc[full].clamp(min=1e-9)[:, None]).clamp(0, 1)
    support = images[full].float()
    del pos, wp, col, wc, images, surface
    torch.cuda.empty_cache()

    # how often was the space at a point seen to be empty?
    through = torch.zeros(len(p), device='cuda')
    for n, T in zip(nodes, poses):
        V = torch.tensor(invert(T), dtype=torch.float32, device='cuda')
        c = p @ V[:3, :3].T + V[:3, 3]
        z = c[:, 2].clamp(min=1e-3)
        x = (c[:, 0] / z * K[0, 0] + K[0, 2]).round().long()
        y = (c[:, 1] / z * K[1, 1] + K[1, 2]).round().long()
        ok = (c[:, 2] > 0.2) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        d = torch.tensor(n['depth'], device='cuda')[y.clamp(0, h - 1), x.clamp(0, w - 1)]
        through += ok & (d > z + 0.10 + 0.03 * z)
    ghost = through > 1.0 * support
    LOG.info('%d measured points, %.0f%% without a photo of them, %.0f%% dropped because later '
             'images see through them', measured, 100 * float((~has).float().mean()),
             100 * float(ghost.float().mean()))
    ok = has & ~ghost
    p, rgb = p[ok].cpu().numpy(), rgb[ok].cpu().numpy()
    write_points(model / 'cloud.ply', p, rgb)

    from .export import write_ply
    show, size = np.arange(len(p)), voxel
    while len(show) > max_splats:  # thin evenly: one point per slightly larger voxel
        size *= 1.05
        cell = np.floor((p - p.min(0)) / size).astype(np.int64)
        n = cell.max(0) + 1
        show = np.unique((cell[:, 0] * n[1] + cell[:, 1]) * n[2] + cell[:, 2], return_index=True)[1]
    m = len(show)
    splats = {'means': p[show].astype(np.float32), 'quats': np.tile(np.float32([1, 0, 0, 0]), (m, 1)),
              'scales': np.full((m, 3), np.log(0.55 * size), np.float32),
              'opacities': np.full(m, 5.0, np.float32),
              'sh0': ((rgb[show] - 0.5) / SH_C0).astype(np.float32)[:, None],
              'shN': np.zeros((m, 0, 3), np.float32)}
    write_ply(model / 'scene.ply', splats)
    cams = [T @ n['T_d_c'] for T, n in zip(poses, nodes)]
    img, _ = render(splats, cams[int(np.argmax([n['sharp'] for n in nodes]))], ex.K, W, H)
    cv2.imwrite(str(model / 'preview.jpg'), (img.cpu().numpy() * 255).astype(np.uint8)[..., ::-1])
    (model / 'trajectory.json').write_text(json.dumps(path))
    LOG.info('Point cloud: %d points at %.0f mm, %d of them for the web, %.1f min', len(p),
             1000 * voxel, m, (time.time() - t0) / 60)
    return {'splats': splats, 'poses': cams, 'voxel': voxel, 'points': len(p),
            'depth_images': len(nodes), 'minutes': (time.time() - t0) / 60}
