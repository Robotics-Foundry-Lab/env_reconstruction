"""NVBLOX dots: the live map of the Navigation tab, rebuilt from the recording on a smooth path.

  1. NVBLOX fuses all depth images on the loop closed path (path.py) into a voxel map
  2. the voxels at the surface become dots, as in the live view but finer (2 cm instead of 5 cm)
  3. each dot gets its colour from the sharpest, closest photos that really see it. NVBLOX's own
     colours leave about a third of the surface grey
"""

import json
import logging
from pathlib import Path
import time
from typing import Dict, List

import cv2
from nvblox_torch.mapper import Mapper
from nvblox_torch.mapper_params import MapperParams
from nvblox_torch.rendering import render_depth_image
from nvblox_torch.sensor import Sensor
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .bagdata import Recording
from .export import write_cloud, write_splats
from .geometry import invert
from .path import smooth_path

LOG = logging.getLogger('envrec.dots')


def tensor(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32, device='cuda')


def fuse(rec: Recording, nodes: List[Dict], poses: np.ndarray, voxel: float, max_depth: float):
    """NVBLOX map of all depth images."""
    params = MapperParams()
    p = params.get_projective_integrator_params()
    p.projective_integrator_max_integration_distance_m = max_depth
    p.projective_integrator_truncation_distance_vox = 4.0
    p.projective_integrator_max_weight = 100.0  # live: 5, to follow changes; here: average all
    params.set_projective_integrator_params(p)
    q = params.get_mesh_integrator_params()
    q.mesh_integrator_min_weight = 0.1
    q.mesh_integrator_weld_vertices = True
    params.set_mesh_integrator_params(q)
    mapper = Mapper(voxel, mapper_parameters=params)
    K = np.array(rec.depth_info.k, float).reshape(3, 3)
    sensor = Sensor.from_camera(K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                                rec.depth_info.width, rec.depth_info.height)
    pose = {n['stamp']: T for n, T in zip(nodes, poses)}
    for stamp, depth in rec.depth_images(pose):
        mapper.add_depth_frame(tensor(np.where(depth > 0.2, depth, 0)),
                               tensor(pose[stamp]).cpu(), sensor)
    return mapper


def surface_points(mapper: Mapper, step: float, eye: np.ndarray):
    """Even points on NVBLOX's mesh with normals towards the cameras."""
    mapper.update_color_mesh()
    mesh = mapper.get_color_mesh()
    v, f = mesh.vertices().float(), mesh.triangles().long()
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = torch.cross(b - a, c - a, dim=1)
    area = n.norm(dim=1) / 2
    n = n / (2 * area[:, None]).clamp(min=1e-12)
    torch.manual_seed(0)
    count = torch.floor(area / step ** 2 + torch.rand(len(area), device=area.device)).long()
    j = torch.repeat_interleave(torch.arange(len(area), device=area.device), count)
    r = torch.rand(len(j), 2, device=area.device)
    s = r[:, :1].sqrt()
    p = (1 - s) * a[j] + s * (1 - r[:, 1:]) * b[j] + s * r[:, 1:] * c[j]
    p, n = p.cpu().numpy(), n[j].cpu().numpy()
    near = eye[cKDTree(eye).query(p)[1]]
    if np.mean(np.einsum('ij,ij->i', near - p, n) < 0) > 0.5:
        n = -n
    LOG.info('NVBLOX: %.0f m2 of surface', float(area.sum()))
    return p, n


def surface_voxels(mapper: Mapper, voxel: float) -> np.ndarray:
    """Centres of the voxels at or behind the surface: what NVBLOX publishes for the live view."""
    blocks, index = mapper.tsdf_layer_view().get_all_blocks()
    grid = torch.stack(torch.meshgrid(*[torch.arange(8, device='cuda')] * 3, indexing='ij'), -1)
    out = []
    for block, i in zip(blocks, index):
        inside = (block[..., 0] <= 0) & (block[..., 1] > 0.1)
        if inside.any():
            out.append(((i.to('cuda') * 8 + grid + 0.5) * voxel)[inside])
    if not out:
        raise RuntimeError('NVBLOX found no surface: are the depth images empty?')
    return torch.cat(out).cpu().numpy()


def drop_small(cells: np.ndarray, min_cells: int) -> np.ndarray:
    """Mask of the cells that belong to a connected piece of at least min_cells."""
    pairs = cKDTree(cells).query_pairs(1.8, output_type='ndarray')
    n = len(cells)
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return np.bincount(label)[label] >= min_cells


def visible_depth(mapper: Mapper, T: np.ndarray, K: np.ndarray, w: int, h: int) -> torch.Tensor:
    """Distance along the camera axis to NVBLOX's surface per pixel, <= 0: none."""
    return render_depth_image(mapper.tsdf_layer_view(), tensor(T).cpu(), tensor(K).cpu(), h, w,
                              10.0, 200).to('cuda').reshape(h, w)


def colorize(rec: Recording, photos: List[Dict], mapper: Mapper, p: np.ndarray, n: np.ndarray,
             best: int = 4):
    """Blends the best few photos per point: sharp, close, seen from the front, not hidden.
    Returns colours and a mask of the points that any photo sees."""
    w, h = rec.size
    K = rec.K
    half = K.copy()
    half[:2] /= 2
    pt, nt = tensor(p), tensor(n)
    score = torch.zeros(len(p), best, device='cuda')
    color = torch.zeros(len(p), best, 3, device='cuda')
    source = torch.zeros(len(p), best, dtype=torch.long, device='cuda')
    ref = np.median([f['sharpness'] for f in photos])
    for i, f in enumerate(photos):
        T = f['T']
        zmap = visible_depth(mapper, T, half, w // 2, h // 2)
        W = tensor(invert(T))
        q = pt @ W[:3, :3].T + W[:3, 3]
        z = q[:, 2].clamp(min=1e-3)
        u, v = q[:, 0] / z * K[0, 0] + K[0, 2], q[:, 1] / z * K[1, 1] + K[1, 2]
        ok = (q[:, 2] > 0.15) & (u > 8) & (u < w - 8) & (v > 8) & (v < h - 8)
        zs = zmap[(v / 2).long().clamp(0, h // 2 - 1), (u / 2).long().clamp(0, w // 2 - 1)]
        cos = (F.normalize(tensor(T[:3, 3]) - pt, dim=1) * nt).sum(1)
        ok &= ((z - zs).abs() < 0.03 + 0.01 * z) & (cos > 0.05)
        s = torch.where(ok, min(f['sharpness'] / ref, 2.0) ** 2 * cos.clamp(min=0)
                        / z.clamp(min=0.5), torch.zeros_like(z))
        img = torch.tensor(rec.decode_photo(f['jpeg']), device='cuda').permute(2, 0, 1)[None]
        grid = torch.stack([(u + 0.5) / w * 2 - 1, (v + 0.5) / h * 2 - 1], 1)[None, None]
        c = F.grid_sample(img.float() / 255, grid, align_corners=False)[0, :, 0].T
        low, slot = score.min(1)
        put = torch.nonzero(s > low)[:, 0]
        score[put, slot[put]] = s[put]
        color[put, slot[put]] = c[put]
        source[put, slot[put]] = i
    # the camera's auto exposure differs per photo: one brightness per photo that makes them agree
    # where they overlap
    gain = torch.ones(len(photos), device='cuda')
    seen = score > 0
    weight = (score / score.max(1, keepdim=True).values.clamp(min=1e-9)) ** 3 * seen
    grey = color.mean(-1)
    usable = seen & (grey > 0.04) & (grey < 0.95)
    for _ in range(20):
        mean = (grey * gain[source] * weight).sum(1) / weight.sum(1).clamp(min=1e-9)
        ratio = mean[:, None] / grey.clamp(min=0.01)
        for i in range(len(photos)):
            m = usable & (source == i)
            if m.sum() > 200:
                gain[i] = ratio[m].median().clamp(0.4, 2.5)
        gain /= gain.median()
    rgb = (color * gain[source][..., None] * weight[..., None]).sum(1)
    rgb = (rgb / weight.sum(1).clamp(min=1e-9)[:, None]).clamp(0, 1)
    return rgb.cpu().numpy(), seen.any(1).cpu().numpy()


def preview(p: np.ndarray, rgb: np.ndarray, voxel: float, path: Path, w: int = 800, h: int = 450):
    """Picture for the list of models: the scan from above without the ceiling, x to the right."""
    low = p[:, 2] < 1.5
    p, rgb = p[low], rgb[low]
    if not len(p):
        return
    lo, hi = np.percentile(p[:, :2], 0.5, axis=0) - 0.1, np.percentile(p[:, :2], 99.5, axis=0) + 0.1
    size = max((hi[0] - lo[0]) / w, (hi[1] - lo[1]) / h)  # m per pixel
    x, y = (p[:, :2] - (lo + hi) / 2).T / size
    img = np.zeros((h, w, 3), np.uint8)
    r = max(1, int(np.ceil(voxel / size)))  # pixels per dot
    order = np.argsort(p[:, 2])  # the highest dot is drawn last
    for dx in range(r):
        for dy in range(r):
            u = np.round(w / 2 + x[order]).astype(int) + dx
            v = np.round(h / 2 - y[order]).astype(int) + dy
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            img[v[ok], u[ok]] = np.round(rgb[order][ok] * 255)
    cv2.imwrite(str(path), img[..., ::-1])


def build(bag: Path, out: Path, voxel: float = 0.02, max_depth: float = 4.0,
          max_speed_deg: float = 45.0, max_photos: int = 500) -> Dict:
    t0 = time.time()
    rec = Recording(bag, max_photos=max_photos)
    nodes = rec.nodes()
    if len(nodes) < 10:
        raise RuntimeError('Almost no depth image has a pose in TF: was Navigation running?')
    poses = smooth_path(rec, nodes)
    loops = poses is not None
    if not loops:
        LOG.warning('This recording has no SLAM trajectory (Lidar SLAM off, or an old recorder): '
                    'using the live path, which jumps when a loop closes')
        poses = np.array([n['live'] for n in nodes])
    stamps = np.array([n['stamp'] for n in nodes])
    use = [i for i, n in enumerate(nodes) if n['speed'] <= max_speed_deg]
    LOG.info('%d of %d depth images used (the others: robot turned faster than %.0f deg/s)',
             len(use), len(nodes), max_speed_deg)
    mapper = fuse(rec, [nodes[i] for i in use], poses[use], voxel, max_depth)

    # The outer layer of NVBLOX's voxels: at most one voxel under the surface, measured straight
    # down (NVBLOX's own distance runs along the camera ray, so flat floors would get holes)
    surface, normal = surface_points(mapper, 0.6 * voxel, poses[:, :3, 3])
    p = surface_voxels(mapper, voxel)
    dist, j = cKDTree(surface).query(p, distance_upper_bound=2.5 * voxel)
    ok = np.isfinite(dist)
    p, j = p[ok], j[ok]
    n = normal[j]
    height = np.einsum('ij,ij->i', p - surface[j], n)
    ok = (height > -voxel) & (height < 0.5 * voxel)
    p, n, height = p[ok], n[ok], height[ok]
    ok = drop_small(np.floor(p / voxel).astype(int), max(20, int(0.02 / voxel ** 2)))
    p, n, height = p[ok], n[ok], height[ok]

    photos = rec.photos()
    for f in photos:
        i = int(np.abs(stamps - f['stamp']).argmin())
        T = rec.tf.lookup('odom', rec.color_frame, f['stamp'])
        f['T'] = None if T is None else poses[i] @ invert(nodes[i]['odom']) @ T
    photos = [f for f in photos if f['T'] is not None]
    # looked up on the surface itself, or the floor would hide its own dots
    rgb, seen = colorize(rec, photos, mapper, p - height[:, None] * n, n)
    if not seen.any():
        raise RuntimeError('No photo sees the scanned surface')
    # dots without a photo take the colour of the next dot, if there is one close by
    dist, j = cKDTree(p[seen]).query(p, distance_upper_bound=max(0.08, 2 * voxel))
    ok = np.isfinite(dist)
    p, rgb = p[ok].astype(np.float32), rgb[seen][j[ok]]

    out.mkdir(parents=True, exist_ok=True)
    write_cloud(out / 'cloud.ply', p, rgb)
    write_splats(out / 'scene.ply', p, rgb, 0.24 * voxel)
    preview(p, rgb, voxel, out / 'preview.jpg')
    (out / 'trajectory.json').write_text(json.dumps(
        [{'stamp': n['stamp'], 'T_map_depth': np.round(T, 5).tolist()}
         for n, T in zip(nodes, poses)]))
    LOG.info('%d dots, %.0f mm apart, %.1f min', len(p), 1000 * voxel, (time.time() - t0) / 60)
    return {'points': p, 'cameras': [f['T'] for f in photos], 'frame': rec.fixed, 'loops': loops,
            'depth_images': len(use), 'minutes': (time.time() - t0) / 60}
