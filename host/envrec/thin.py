"""What NVBLOX loses: legs of tables and chairs, rails, handles, and much of the floor.

NVBLOX averages the distance along all camera rays that pass near a voxel. Beside a leg many more rays
pass by than hit it, so it is averaged away, although each depth image shows it. Here every spot is
counted instead: how many depth images measured something there, and how many looked through it. What
is clearly there and not in the cloud yet is added to it.

The floor has the same problem: the camera stands 12 cm above it, so its rays skim over the floor for
metres before they hit something. Whatever was measured at the height of the floor is floor."""

import logging
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .geometry import invert, rotation_angle

LOG = logging.getLogger('envrec.thin')
FAR = 2.5           # m, further away the depth camera is too inexact for thin things
MOVED = 0.03        # m, or
TURNED = 0.04       # rad: images from the same place have the same errors, they count once
AT_ONCE = 200       # images. Limits the memory for a whole building
EDGE = 0.03         # m, and per m of distance: more is the edge of something
EXACT = 0.03        # m, how well images from different places agree close up
SEEN = 5            # images that must have measured something at a spot,
SHARE = 0.35        # and their share of those that would have seen it
KEEP = 0.6          # of the largest count around: the middle of a leg
FLOOR = 0.04        # m, measured points this close to its height are floor,
FLOOR_FAR = 1.8     # m, up to this distance
SMALLEST = 40       # dots that hang together


def _apart(poses: np.ndarray) -> List[int]:
    """Images that were taken from different places."""
    use: List[int] = []
    for i, T in enumerate(poses):
        if not use or np.linalg.norm(T[:3, 3] - poses[use[-1]][:3, 3]) > MOVED \
                or rotation_angle(T[:3, :3].T @ poses[use[-1]][:3, :3]) > TURNED:
            use.append(i)
    return use


def _gpu(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32, device='cuda')


def _jump(z: torch.Tensor, size) -> torch.Tensor:
    """Largest difference of the distances in the pixels around."""
    pad = size[0] // 2, size[1] // 2
    return F.max_pool2d(z[None, None], size, 1, pad)[0, 0] + F.max_pool2d(-z[None, None], size, 1, pad)[0, 0]


def _measured_cells(images, K, voxel: float, far: float, floor_z: float):
    """Voxels in which at least three of these images measured a point. And of the floor: squares of the
    size of a voxel, how many images measured it there, and the sum of the heights."""
    found, floor = [], []
    for z, T in images:
        # between a thing and what is behind it the camera measures points that aren't
        # there. On a floor at a flat angle the distance changes fast too, but only along one direction
        jump = torch.minimum(_jump(z, (1, 3)), _jump(z, (3, 1)))
        v, u = torch.nonzero((z > 0.2) & (z < far) & (jump < EDGE + EDGE * z), as_tuple=True)
        z, T = z[v, u], _gpu(T)
        q = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        q = q @ T[:3, :3].T + T[:3, 3]
        found.append(torch.floor(q / voxel).long())
        low = q[(z < FLOOR_FAR) & ((q[:, 2] - floor_z).abs() < FLOOR)]
        square, back, n = torch.floor(low[:, :2] / voxel).long().unique(dim=0, return_inverse=True, return_counts=True)
        height = torch.zeros(len(square), device='cuda').index_add_(0, back, low[:, 2]) / n
        floor.append(torch.cat([square, height[:, None]], 1).cpu().numpy())
    floor = np.concatenate(floor)
    square, back, n = np.unique(floor[:, :2].astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    floor = square, n, np.bincount(back.ravel(), floor[:, 2], len(square))
    low = torch.stack([c.amin(0) for c in found if len(c)]).amin(0) if any(map(len, found)) else None
    if low is None:
        return np.zeros((0, 3), np.int64), floor
    size = torch.stack([c.amax(0) for c in found if len(c)]).amax(0) - low + 1
    keys = [(((c[:, 0] - low[0]) * size[1] + c[:, 1] - low[1]) * size[2] + c[:, 2] - low[2]).unique()
            for c in found]
    key, count = torch.zeros(0, dtype=torch.long, device='cuda'), torch.zeros(0, dtype=torch.long, device='cuda')
    for k in range(0, len(keys), 50):
        some = torch.cat([key, *keys[k:k + 50]])
        n = torch.cat([count, torch.ones(len(some) - len(key), dtype=torch.long, device='cuda')])
        key, back = some.unique(return_inverse=True)
        count = torch.zeros_like(key).index_add_(0, back, n)
    key = key[count >= 3]
    cell = torch.stack([key // (size[1] * size[2]), key // size[2] % size[1], key % size[2]], 1) + low
    return cell.cpu().numpy(), floor


def _floor_height(p: np.ndarray, n: np.ndarray) -> float:
    """The map frame starts on the floor, so it is close to 0."""
    z = p[(n[:, 2] > 0.9) & (np.abs(p[:, 2]) < 0.15), 2]
    if len(z) < 200:
        return 0.0
    count, edge = np.histogram(z, bins=np.arange(-0.15, 0.16, 0.01))
    count = np.convolve(count, np.ones(3), 'same')
    return float(edge[count.argmax()] + 0.005)


def _floor(squares: List, p: np.ndarray, floor_z: float, voxel: float) -> np.ndarray:
    """Dots of the floor that the cloud doesn't have."""
    square = np.concatenate([s for s, _, _ in squares])
    square, back = np.unique(square, axis=0, return_inverse=True)
    n = np.bincount(back.ravel(), np.concatenate([n for _, n, _ in squares]), len(square))
    height = np.bincount(back.ravel(), np.concatenate([z for _, _, z in squares]), len(square)) / np.maximum(n, 1)
    ok = n >= 3
    out = np.c_[(square[ok] + 0.5) * voxel, height[ok]]
    have = p[np.abs(p[:, 2] - floor_z) < 0.05, :2]
    if len(have) and len(out):
        out = out[np.isinf(cKDTree(have).query(out[:, :2], distance_upper_bound=0.9 * voxel, workers=-1)[0])]
    if len(out):        # even, as it is
        _, j = cKDTree(out[:, :2]).query(out[:, :2], k=min(30, len(out)), workers=-1)
        out[:, 2] = np.median(out[j.reshape(len(out), -1), 2], axis=1)
    return out


def _look(q: torch.Tensor, z: torch.Tensor, T: np.ndarray, K: torch.Tensor, far: float):
    """Points q that this image would show: which, their distance, and how much further away the image
    measured something, in the pixel around that fits best."""
    h, w = z.shape
    W = _gpu(invert(T))
    c = q @ W[:3, :3].T + W[:3, 3]
    deep = c[:, 2].clamp(min=1e-3)
    u = (c[:, 0] / deep * K[0, 0] + K[0, 2]).round()
    v = (c[:, 1] / deep * K[1, 1] + K[1, 2]).round()
    i = torch.nonzero((c[:, 2] > 0.2) & (deep < far) & (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1))[:, 0]
    u, v, deep = u[i].long(), v[i].long(), deep[i]
    best = torch.full_like(deep, torch.inf)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            there = z[v + b, u + a]
            off = torch.where(there > 0, there - deep, torch.inf)
            best = torch.where(off.abs() < best.abs(), off, best)
    return i, deep, best


def thin_parts(rec, nodes: List[Dict], poses: np.ndarray, p: np.ndarray, n: np.ndarray, voxel: float,
               max_depth: float) -> Tuple[np.ndarray, np.ndarray]:
    """Dots that the cloud p with normals n misses, and their normals (towards the cameras)."""
    far = min(FAR, max_depth)
    use = _apart(poses)
    pose = {nodes[i]['stamp']: poses[i] for i in use}
    K = _gpu(np.array(rec.depth_info.k, float).reshape(3, 3))
    tree = cKDTree(p)

    def parts():
        some = []
        for stamp, depth in rec.depth_images(pose):
            some.append((_gpu(depth), pose[stamp]))
            if len(some) == AT_ONCE:
                yield some
                some = []
        if some:
            yield some

    cells, squares = [np.zeros((0, 3), np.int64)], []
    floor_z = _floor_height(p, n)
    for some in parts():
        c, floor = _measured_cells(some, K, voxel, far, floor_z)
        squares.append(floor)
        away, _ = tree.query((c + 0.5) * voxel, distance_upper_bound=1.3 * voxel, workers=-1)
        cells.append(c[np.isinf(away)])
    ground = _floor(squares, p, floor_z, voxel)
    q = (np.unique(np.concatenate(cells), axis=0) + 0.5) * voxel
    q = q[np.abs(q[:, 2] - floor_z) > FLOOR]
    nothing = ground, np.tile([0.0, 0, 1], (len(ground), 1))
    if not len(q):
        return nothing
    hits, through, nearest = np.zeros(len(q)), np.zeros(len(q)), np.full(len(q), np.inf)
    ways = np.zeros((len(q), 3))
    for some in parts():
        eyes = np.array([T[:3, 3] for _, T in some])
        reach = far * 1.5
        mine = np.nonzero(np.all((q > eyes.min(0) - reach) & (q < eyes.max(0) + reach), axis=1))[0]
        if not len(mine):
            continue
        x = _gpu(q[mine])
        hit, miss = torch.zeros(len(x), device='cuda'), torch.zeros(len(x), device='cuda')
        close, way = torch.full_like(hit, torch.inf), torch.zeros_like(x)
        for z, T in some:
            i, deep, off = _look(x, z, T, K, far)
            tolerance = EXACT + 0.01 * deep ** 2
            here = off.abs() < tolerance
            hit[i] += here
            miss[i] += (off > 2 * tolerance + 0.03) & torch.isfinite(off)
            i = i[here]
            close[i] = torch.minimum(close[i], deep[here])
            way[i] += F.normalize(_gpu(T[:3, 3]) - x[i], dim=1)
        hits[mine] += hit.cpu().numpy()
        through[mine] += miss.cpu().numpy()
        nearest[mine] = np.minimum(nearest[mine], close.cpu().numpy())
        ways[mine] += way.cpu().numpy()
    share = hits / np.maximum(hits + through, 1)
    ok = (hits >= SEEN) & (share >= SHARE)
    # In front of or behind a surface of the cloud, by no more than the camera is off at this distance:
    # that is the same surface
    away, dot = tree.query(q, workers=-1)
    across = np.einsum('ni,ni->n', q - p[dot], n[dot])
    beside = np.sqrt(np.maximum(away ** 2 - across ** 2, 0))
    ok &= ~((beside < 1.5 * voxel) & (np.abs(across) < 0.03 + 0.015 * np.minimum(nearest, far) ** 2))
    q, ways, weight = q[ok], ways[ok], (hits * share)[ok]
    if not len(q):
        return nothing
    # images off by a centimetre or two make a leg too thick: keep where most agree
    around = cKDTree(q)
    pairs = around.query_pairs(2.6 * voxel, output_type='ndarray')
    most = weight.copy()
    np.maximum.at(most, pairs[:, 0], weight[pairs[:, 1]])
    np.maximum.at(most, pairs[:, 1], weight[pairs[:, 0]])
    ok = weight >= KEEP * most
    q, ways = q[ok], ways[ok]
    # single specks are noise, unless they continue something
    pairs = cKDTree(q).query_pairs(2.5 * voxel, output_type='ndarray')
    _, piece = connected_components(sparse.coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(q),) * 2), directed=False)
    ok = np.bincount(piece)[piece] >= SMALLEST * (0.02 / voxel)
    q, ways = q[ok], ways[ok]
    LOG.info('Added what the depth images show and NVBLOX lost: %d dots of legs and other thin things, '
             '%.1f m2 of floor', len(q), len(ground) * voxel ** 2)
    return (np.concatenate([q, nothing[0]]),
            np.concatenate([ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9), nothing[1]]))

