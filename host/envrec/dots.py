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

from .bagdata import open_recording, Recording
from .export import write_cloud, write_photos
from .geometry import invert, Near
from .path import camera_path, parts_of, posed_photos, save_path
from .refine import refine
from .thin import thin_parts

LOG = logging.getLogger('envrec.dots')
CELL = 4.0              # m, the map moves between GPU and main memory in squares of this size
MAX_BLOCKS = 200000     # of 8x8x8 voxels, 4 kB each, on the GPU before parts of the map move out
SEE = 10.0              # m, how far photos are looked up in the map
GREY = 0.35             # colour of the dots that only photos in the dark see


def tensor(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32, device='cuda')


def empty_map(voxel: float, max_depth: float = 4.0) -> Mapper:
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
    m = params.get_block_memory_pool_params()
    m.num_preallocated_blocks = 64  # default 2048: 260 MB for a feature layer that stays empty
    params.set_block_memory_pool_params(m)
    return Mapper(voxel, mapper_parameters=params)


class World:
    """An NVBLOX map of any size. Only the part around the camera is on the GPU, the rest waits in main
    memory. A depth image changes nothing further away than max_depth, so the result is the same."""

    def __init__(self, voxel: float, max_depth: float):
        self.voxel, self.max_depth = voxel, max_depth
        self.blocks: Dict[tuple, np.ndarray] = {}   # x, y, z of a block -> [8,8,8,2] distance, weight
        self.cells: Dict[tuple, List[tuple]] = {}   # square of the floor -> its blocks
        self.gpu, self.here, self.changed = None, set(), False
        self.moves = 0

    def around(self, eye: np.ndarray, reach: float) -> Mapper:
        """The map on the GPU, with everything up to reach from the eye."""
        need = self.squares(eye, reach)
        if self.gpu is not None and need <= self.here:
            return self.gpu
        if self.gpu is not None:
            more = sum(len(self.cells.get(c, ())) for c in need - self.here)
            if self.gpu.tsdf_layer_view().num_blocks() + more > MAX_BLOCKS:
                self.free()
                self.moves += 1
        if self.gpu is None:
            self.gpu = empty_map(self.voxel, self.max_depth)
            need = self.squares(eye, reach + CELL)      # so that it doesn't move again at once
        new = need - self.here
        put_blocks(self.gpu, [i for c in sorted(new) for i in self.cells.get(c, ())], self.blocks)
        self.here |= new
        return self.gpu

    @staticmethod
    def squares(eye: np.ndarray, reach: float) -> set:
        (x0, y0), (x1, y1) = [np.floor((eye[:2] + r) / CELL).astype(int) for r in (-reach, reach)]
        return {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}

    def store(self):
        """Copy what is on the GPU to main memory."""
        if self.gpu is None or not self.changed:
            return
        blocks, index = self.gpu.tsdf_layer_view().get_all_blocks()
        for k in range(0, len(blocks), 4000):
            some = torch.stack(blocks[k:k + 4000]).cpu().numpy()
            for i, block in zip(torch.stack(index[k:k + 4000]).tolist(), some):
                i = tuple(i)
                if i not in self.blocks:
                    square = (int(np.floor(i[0] * 8 * self.voxel / CELL)),
                              int(np.floor(i[1] * 8 * self.voxel / CELL)))
                    self.cells.setdefault(square, []).append(i)
                self.blocks[i] = block.copy()
        self.changed = False

    def free(self):
        """Give the GPU memory back, the map stays."""
        self.store()
        self.gpu, self.here = None, set()
        torch.cuda.empty_cache()


def put_blocks(mapper: Mapper, index: List[tuple], blocks: Dict[tuple, np.ndarray]):
    layer = mapper.tsdf_layer_view()
    for k in range(0, len(index), 4000):
        some = index[k:k + 4000]
        data = torch.from_numpy(np.stack([blocks[i] for i in some])).to('cuda')
        for at, block in zip(torch.tensor(some, dtype=torch.int32), data):
            layer.allocate_block_at_index(at)
            layer.get_block_at_index(at).copy_(block)


def fuse(rec: Recording, nodes: List[Dict], poses: np.ndarray, voxel: float,
         max_depth: float) -> World:
    """NVBLOX map of all depth images."""
    world = World(voxel, max_depth)
    K = np.array(rec.depth_info.k, float).reshape(3, 3)
    sensor = Sensor.from_camera(K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                                rec.depth_info.width, rec.depth_info.height)
    pose = {n['stamp']: T for n, T in zip(nodes, poses)}
    # max_depth counts along the camera's axis, the corners of the image reach further. Plus some room
    # for the voxels behind the surface
    corners = np.array([[u, v, 1.0] for u in (0, rec.depth_info.width)
                        for v in (0, rec.depth_info.height)]) @ np.linalg.inv(K).T
    reach = max_depth * np.linalg.norm(corners, axis=1).max() + 0.5
    last = time.time()
    for k, (stamp, depth) in enumerate(rec.depth_images(pose)):
        if time.time() - last > 5:
            last = time.time()
            LOG.info('  fusing: depth image %d of %d', k + 1, len(pose))
        mapper = world.around(pose[stamp][:3, 3], reach)
        mapper.add_depth_frame(tensor(np.where(depth > 0.2, depth, 0)),
                               tensor(pose[stamp]).cpu(), sensor)
        world.changed = True
    world.store()
    if not world.blocks:
        raise RuntimeError('NVBLOX found no surface: are the depth images empty?')
    if world.moves:
        LOG.info('Large map: %d blocks, %.1f GB; its part on the GPU was changed %d times',
                 len(world.blocks), len(world.blocks) * 4096 / 1e9, world.moves)
    return world


def mesh_pieces(world: World, piece: int = 4000):
    """The corners a, b, c of the triangles of NVBLOX's mesh, `piece` blocks of the map at a time.

    While NVBLOX makes a mesh it needs about six times the memory of the map, too much for a whole
    floor on an 8 GB GPU. So some blocks at a time are copied to a small map and meshed there."""
    voxel, order = world.voxel, sorted(world.blocks)
    corner = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    for start in range(0, len(order), piece):
        own = order[start:start + piece]
        # the mesh of a block ends in the first voxels of the next blocks
        need = {(x + i, y + j, z + k) for x, y, z in own for i, j, k in corner} & world.blocks.keys()
        small = empty_map(voxel)
        put_blocks(small, sorted(need), world.blocks)
        small.update_color_mesh()
        mesh = small.get_color_mesh()
        v, f = mesh.vertices().float(), mesh.triangles().long()
        if len(f):
            abc = v[f]
            # leave out the triangles of the neighbours, they come with their own piece
            mine = torch.tensor(own, device='cuda')
            low = mine.amin(0)
            size = mine.amax(0) - low + 1
            grid = torch.zeros(tuple(size.tolist()), dtype=torch.bool, device='cuda')
            grid[tuple((mine - low).T)] = True
            block = torch.floor((abc.mean(1) / voxel - 0.5) / 8).long() - low
            ok = ((block >= 0) & (block < size)).all(1)
            ok[ok.clone()] = grid[tuple(block[ok].T)]
            yield abc[ok].unbind(1)
        del small, mesh, v, f


def surface_points(world: World, step: float, eye: np.ndarray):
    """Even points on NVBLOX's mesh with normals towards the cameras."""
    torch.manual_seed(0)
    points, normals, total = [], [], 0.0
    for a, b, c in mesh_pieces(world):
        n = torch.cross(b - a, c - a, dim=1)
        area = n.norm(dim=1) / 2
        n = n / (2 * area[:, None]).clamp(min=1e-12)
        count = torch.floor(area / step ** 2 + torch.rand(len(area), device=area.device)).long()
        j = torch.repeat_interleave(torch.arange(len(area), device=area.device), count)
        r = torch.rand(len(j), 2, device=area.device)
        s = r[:, :1].sqrt()
        p = (1 - s) * a[j] + s * (1 - r[:, 1:]) * b[j] + s * r[:, 1:] * c[j]
        points.append(p.cpu().numpy())
        normals.append(n[j].cpu().numpy())
        total += float(area.sum())
    if not points:
        raise RuntimeError('NVBLOX found no surface: are the depth images empty?')
    p, n = np.concatenate(points), np.concatenate(normals)
    near = eye[cKDTree(eye).query(p, workers=-1)[1]]
    if np.mean(np.einsum('ij,ij->i', near - p, n) < 0) > 0.5:
        n = -n
    LOG.info('NVBLOX: %.0f m2 of surface', total)
    return p, n


def surface_voxels(world: World) -> np.ndarray:
    """Centres of the voxels at or behind the surface: what NVBLOX publishes for the live view."""
    order, out = sorted(world.blocks), []
    for k in range(0, len(order), 4000):
        some = np.array(order[k:k + 4000])
        block = np.stack([world.blocks[i] for i in order[k:k + 4000]])
        b, *cell = np.nonzero((block[..., 0] <= 0) & (block[..., 1] > 0.1))
        out.append(((some[b] * 8 + np.stack(cell, 1) + 0.5) * world.voxel).astype(np.float32))
    return np.concatenate(out)


def drop_small(cells: np.ndarray, min_cells: int) -> np.ndarray:
    """Mask of the cells that belong to a connected piece of at least min_cells."""
    pairs = cKDTree(cells).query_pairs(1.8, output_type='ndarray')
    n = len(cells)
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return np.bincount(label)[label] >= min_cells


def visible_depth(world: World, T: np.ndarray, K: np.ndarray, w: int, h: int) -> torch.Tensor:
    """Distance along the camera axis to NVBLOX's surface per pixel, <= 0: none."""
    mapper = world.around(T[:3, 3], SEE)
    return render_depth_image(mapper.tsdf_layer_view(), tensor(T).cpu(), tensor(K).cpu(), h, w,
                              SEE, 200).to('cuda').reshape(h, w)


def cover(zmap: torch.Tensor, q: torch.Tensor, T: np.ndarray, K: np.ndarray, voxel: float):
    """Draws dots that NVBLOX's map doesn't have into a depth image of it."""
    h, w = zmap.shape
    W = tensor(invert(T))
    c = q @ W[:3, :3].T + W[:3, 3]
    c = c[c[:, 2] > 0.15]
    z = c[:, 2]
    u, v = c[:, 0] / z * K[0, 0] + K[0, 2], c[:, 1] / z * K[1, 1] + K[1, 2]
    radius = (0.5 * voxel * K[0, 0] / z).round().clamp(max=8)
    out = torch.where(zmap > 0, zmap, torch.inf).flatten()
    most = int(radius.max()) if len(z) else -1
    for a in range(-most, most + 1):
        for b in range(-most, most + 1):
            x, y = (u + a).long(), (v + b).long()
            ok = (radius >= max(abs(a), abs(b))) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            out.scatter_reduce_(0, y[ok] * w + x[ok], z[ok], 'amin')
    return torch.where(torch.isfinite(out), out, 0).reshape(h, w)


def colorize(rec: Recording, photos: List[Dict], world: World, p: np.ndarray, n: np.ndarray,
             best: int = 4, extra: int = 0):
    """Blends the best few photos per point: sharp, close, seen from the front, not hidden.
    extra: so many points at the end are not in NVBLOX's map.
    Returns colours, a mask of the points that any photo sees, and one of those in photos too dark to use."""
    w, h = rec.size
    K = rec.K
    half = K.copy()
    half[:2] /= 2
    # in main memory, each photo only needs the points around it on the GPU
    score = torch.zeros(len(p), best)
    color = torch.zeros(len(p), best, 3)
    source = torch.zeros(len(p), best, dtype=torch.int32)
    dark = np.zeros(len(p), bool)
    ref = np.median([f['sharpness'] for f in photos])
    near = Near(p)
    last = time.time()
    for i, f in enumerate(photos):
        if time.time() - last > 5:
            last = time.time()
            LOG.info('  colours: photo %d of %d', i + 1, len(photos))
        T = f['T']
        zmap = visible_depth(world, T, half, w // 2, h // 2)
        some = near(T[:3, 3], SEE + 0.5)
        if extra:
            zmap = cover(zmap, tensor(p[some[some >= len(p) - extra]]), T, half, world.voxel)
        if not len(some):
            continue
        pt, nt = tensor(p[some]), tensor(n[some])
        W = tensor(invert(T))
        q = pt @ W[:3, :3].T + W[:3, 3]
        z = q[:, 2].clamp(min=1e-3)
        u, v = q[:, 0] / z * K[0, 0] + K[0, 2], q[:, 1] / z * K[1, 1] + K[1, 2]
        ok = (q[:, 2] > 0.15) & (u > 8) & (u < w - 8) & (v > 8) & (v < h - 8)
        zs = zmap[(v / 2).long().clamp(0, h // 2 - 1), (u / 2).long().clamp(0, w // 2 - 1)]
        cos = (F.normalize(tensor(T[:3, 3]) - pt, dim=1) * nt).sum(1)
        ok &= ((z - zs).abs() < 0.03 + 0.01 * z) & (cos > 0.05)
        ok = torch.nonzero(ok)[:, 0]
        u, v, z, cos = u[ok], v[ok], z[ok], cos[ok]
        s = min(f['sharpness'] / ref, 2.0) ** 2 * cos / z.clamp(min=0.5)
        image = rec.decode_photo(f['jpeg'])
        if np.percentile(image, 95) < 40:       # lights off, or the camera's exposure had not settled yet
            dark[some[ok.cpu().numpy()]] = True
            continue
        img = torch.tensor(image, device='cuda').permute(2, 0, 1)[None]
        grid = torch.stack([(u + 0.5) / w * 2 - 1, (v + 0.5) / h * 2 - 1], 1)[None, None]
        c = F.grid_sample(img.float() / 255, grid, align_corners=False)[0, :, 0].T
        at, s, c = torch.from_numpy(some)[ok.cpu()], s.cpu(), c.cpu()
        low, slot = score[at].min(1)
        put = s > low
        at, slot = at[put], slot[put]
        score[at, slot] = s[put]
        color[at, slot] = c[put]
        source[at, slot] = i
    # the camera's auto exposure differs per photo: one brightness per photo that makes them agree
    # where they overlap
    gain = torch.ones(len(photos))
    seen = score > 0
    weight = (score / score.max(1, keepdim=True).values.clamp(min=1e-9)) ** 3 * seen
    grey = color.mean(-1)
    usable = torch.nonzero((seen & (grey > 0.04) & (grey < 0.95)).flatten())[:, 0]
    photo = source.flatten()[usable].long()
    usable = usable[torch.argsort(photo)]           # by photo, to look at each photo's points only
    ends = torch.bincount(photo, minlength=len(photos)).cumsum(0).tolist()
    for _ in range(20):
        mean = (grey * gain[source.long()] * weight).sum(1) / weight.sum(1).clamp(min=1e-9)
        ratio = (mean[:, None] / grey.clamp(min=0.01)).flatten()[usable]
        for i, (a, b) in enumerate(zip([0, *ends], ends)):
            if b - a > 200:
                gain[i] = ratio[a:b].median().clamp(0.4, 2.5)
        gain /= gain.median()
    rgb = (color * gain[source.long()][..., None] * weight[..., None]).sum(1)
    rgb = (rgb / weight.sum(1).clamp(min=1e-9)[:, None]).clamp(0, 1)
    return rgb.numpy(), seen.any(1).numpy(), dark


def borrow(p: np.ndarray, n: np.ndarray, rgb: np.ndarray, seen: np.ndarray, extra: int, voxel: float):
    """Colours for the dots without a photo: the depth camera sees more than the colour camera, above all
    below it. They look like what is next to them. Without that close by they are left out; not so the
    floor and the extra dots at the end, which are thin things: the lower part of a leg is a leg too."""
    level = (np.abs(n[:, 2]) > 0.9) & (np.abs(p[:, 2]) < 0.1)
    thin = np.arange(len(p)) >= len(p) - extra
    rgb, ok = rgb.copy(), seen.copy()
    for mine, reach, count in ((level, np.inf, 150), (thin & ~level, 0.6, 5), (~thin & ~level, max(0.08, 2 * voxel), 1)):
        have, need = np.nonzero(mine & seen)[0], np.nonzero(mine & ~seen)[0]
        if len(have) < count or not len(need):
            continue
        tree, color = cKDTree(p[have]), rgb[have]
        # some at a time: 150 neighbours each for the millions of floor dots of a building fill the memory
        for k in range(0, len(need), 100000):
            part = need[k:k + 100000]
            away, j = tree.query(p[part], k=count, distance_upper_bound=reach, workers=-1)
            away, j = away.reshape(len(part), -1), j.reshape(len(part), -1)
            close = np.isfinite(away)
            some = close.any(1)
            around = np.where(close[..., None], color[np.where(close, j, 0)], np.nan)[some]
            rgb[part[some]] = np.nanmedian(around, axis=1)
            ok[part[some]] = True
    return ok, rgb


def in_the_dark(p: np.ndarray, n: np.ndarray, rgb: np.ndarray, seen: np.ndarray, dark: np.ndarray, extra: int,
                voxel: float):
    """borrow(), and the walls of dark rooms stay: the depth camera needs no light. What only photos in the
    dark see becomes grey, as well as what is next to it. Nearly black dots become a little brighter, or
    they could not be told from the background of the 3D view."""
    dark = dark & ~seen
    grey = rgb.copy()
    grey[dark] = GREY
    ok, out = borrow(p, n, rgb, seen, extra, voxel)
    late, there = borrow(p, n, grey, seen | dark, extra, voxel)
    use = dark | (late & ~ok)
    out[use] = there[use]
    most = out.max(1, keepdims=True)
    return ok | late, out + np.maximum(0.15 - 0.75 * most, 0)       # 0 -> 0.15, from 0.2 on unchanged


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
          max_speed_deg: float = 45.0, fit: bool = True, distances: str = 'camera') -> Dict:
    t0 = time.time()
    rec = open_recording(bag, distances=distances)
    nodes, poses, loops = camera_path(rec)
    if fit:
        poses, rec.depth_error = refine(rec, nodes, poses, parts_of(rec),
                                        getattr(rec, 'known_error', None))
    use = [i for i, n in enumerate(nodes) if n['speed'] <= max_speed_deg]
    LOG.info('%d of %d depth images used (the others: robot turned faster than %.0f deg/s)',
             len(use), len(nodes), max_speed_deg)
    world = fuse(rec, [nodes[i] for i in use], poses[use], voxel, max_depth)

    # The outer layer of NVBLOX's voxels: at most one voxel under the surface, measured straight
    # down (NVBLOX's own distance runs along the camera ray, so flat floors would get holes)
    surface, normal = surface_points(world, 0.6 * voxel, poses[:, :3, 3])
    p = surface_voxels(world)
    dist, j = cKDTree(surface).query(p, distance_upper_bound=2.5 * voxel, workers=-1)
    ok = np.isfinite(dist)
    p, j = p[ok], j[ok]
    n = normal[j]
    height = np.einsum('ij,ij->i', p - surface[j], n)
    ok = (height > -voxel) & (height < 0.5 * voxel)
    p, n, height = p[ok], n[ok], height[ok]
    ok = drop_small(np.floor(p / voxel).astype(int), max(20, int(0.02 / voxel ** 2)))
    p, n, height = p[ok], n[ok], height[ok]

    # table legs and other thin things, which NVBLOX averages away
    world.free()
    thin, way = thin_parts(rec, [nodes[i] for i in use], poses[use], p, n, voxel, max_depth)
    p, n = np.concatenate([p, thin]), np.concatenate([n, way])
    height = np.concatenate([height, np.zeros(len(thin))])

    photos = posed_photos(rec, nodes, poses)
    # looked up on the surface itself, or the floor would hide its own dots
    rgb, seen, dark = colorize(rec, photos, world, p - height[:, None] * n, n, extra=len(thin))
    if not (seen | dark).any():
        raise RuntimeError('No photo sees the scanned surface')
    ok, rgb = in_the_dark(p, n, rgb, seen, dark, len(thin), voxel)
    p, rgb = p[ok].astype(np.float32), rgb[ok]

    out.mkdir(parents=True, exist_ok=True)
    (out / 'cloud_nvblox.ply').unlink(missing_ok=True)      # of an earlier build, see scene.py
    write_cloud(out / 'cloud.ply', p, rgb)
    preview(p, rgb, voxel, out / 'preview.jpg')
    write_photos(out, rec, photos, again=True)
    (out / 'trajectory.json').write_text(json.dumps(
        [{'stamp': n['stamp'], 'T_map_depth': np.round(T, 5).tolist()}
         for n, T in zip(nodes, poses)]))
    (out / 'camera.json').write_text(json.dumps({'depth_error': round(rec.depth_error, 5),
                                                 'distances': rec.distances}))
    save_path(out / 'path.json', nodes, poses, loops, parts_of(rec))
    LOG.info('%d dots, %.0f mm apart, %.1f min', len(p), 1000 * voxel, (time.time() - t0) / 60)
    return {'points': p, 'cameras': [f['T'] for f in photos], 'frame': rec.fixed, 'loops': loops,
            'depth_images': len(use), 'minutes': (time.time() - t0) / 60}
