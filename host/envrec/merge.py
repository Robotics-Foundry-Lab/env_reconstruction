"""Puts several recordings into one frame, so that they can be built as one model.

Every recording has its own map frame: it starts where the robot stood. All of them are level, in
metres and have the floor at height 0, so between two of them only a turn and a shift are unknown.

  1. a coarse NVBLOX map per recording, to know the depth of each photo
  2. the same details in photos of both recordings (SIFT), as points in 3D: each pair of photos that
     fits together votes for a turn and shift, and the one that most pairs agree on wins
     Outdoors the same things are often only seen from far away, where the depth camera measures
     nothing. Then the directions in which they are seen from both paths tell the turn and shift
  3. if the photos find nothing (other light, other direction): the outline of the walls from above
     is tried in all directions
  4. the surfaces are moved exactly onto each other (ICP)
  5. check: what photos of one recording should see of the other one's map has to be there
  6. each path is bent a little by its own drift, so a turn and shift alone would double the walls.
     All paths go into one pose graph, tied together wherever photos see the same

The result is work/<merged>/merge.json with the poses of all recordings in one frame. Merged reads
it: the later steps use it like a single recording.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from .bagdata import nearer, Recording
from .geometry import invert, visited
from .path import camera_path, posed_photos, _inv, solve_graph
from .refine import refine
from .visual import alike

LOG = logging.getLogger('envrec.merge')
VOXEL = 0.04            # m, of the coarse maps
DETAILS = 1500          # per photo
FAR_DETAILS = 4000      # per photo, if they may be far away,
FAR_PAIRS = 20000       # and pairs of photos that are compared for them
PHOTOS = 150            # per recording, spread evenly; up to 3 times as many in a large area
SMALL = 4               # depth is looked up in pictures this much smaller
MAPS = 3                # coarse maps kept in GPU memory, others wait in main memory
COLORS = [(0.95, 0.62, 0.22), (0.30, 0.62, 0.98), (0.42, 0.80, 0.42), (0.90, 0.42, 0.66),
          (0.72, 0.58, 0.95), (0.35, 0.80, 0.80), (0.88, 0.83, 0.38), (0.75, 0.75, 0.75)]


def pose(yaw: float, t) -> np.ndarray:
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:3, 3] = t
    return T


def move(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


def fit(a: np.ndarray, b: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Turn around the vertical and shift that bring the points b onto a."""
    w = np.ones(len(a)) if w is None else w
    ca, cb = np.average(a, 0, w), np.average(b, 0, w)
    p, q = a - ca, b - cb
    yaw = np.arctan2((w * (q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0])).sum(),
                     (w * (q[:, 0] * p[:, 0] + q[:, 1] * p[:, 1])).sum())
    T = pose(yaw, 0)
    T[:3, 3] = ca - T[:3, :3] @ cb
    return T


class Scan:
    """One recording with its coarse map and the details of its photos in 3D."""

    loaded: List['Scan'] = []                   # those with a map in GPU memory, the last used last

    def __init__(self, rec: Recording, nodes: List[Dict], poses: np.ndarray, photos: List[Dict],
                 details: bool = True):
        from .dots import surface_points
        self.rec, self.nodes, self.poses = rec, nodes, poses
        self._map = None
        self.p, self.n = surface_points(self.map, 0.05, poses[:, :3, 3])
        sharp = 0.3 * np.median([f['sharpness'] for f in photos])
        photos = [f for f in photos if f['sharpness'] >= sharp]
        self.photos = photos[::int(np.ceil(len(photos) / np.clip(12 * visited(poses), PHOTOS, 3 * PHOTOS)))]
        w, h = rec.size
        self.small = (w // SMALL, h // SMALL)
        self.K = rec.K.copy()
        self.K[:2] /= SMALL
        self.depth = [self.see(f['T']) for f in self.photos]
        if details:
            self.details()

    @property
    def map(self):
        from .dots import fuse
        if self in Scan.loaded:
            Scan.loaded.remove(self)
        while len(Scan.loaded) >= MAPS:
            Scan.loaded.pop(0)._map.free()
        if self._map is None:
            use = [i for i, n in enumerate(self.nodes) if n['speed'] <= 45]
            self._map = fuse(self.rec, [self.nodes[i] for i in use], self.poses[use], VOXEL, 4.0)
        Scan.loaded.append(self)
        return self._map

    def see(self, T: np.ndarray):
        from .dots import visible_depth
        return visible_depth(self.map, T, self.K, *self.small)

    def details(self):
        import torch
        sift = cv2.SIFT_create(DETAILS, contrastThreshold=0.02)
        self.at, self.points, self.looks = [], [], []      # per photo: pixel, point in the map, look
        for f, depth in zip(self.photos, self.depth):
            grey = cv2.cvtColor(self.rec.decode_photo(f['jpeg']), cv2.COLOR_RGB2GRAY)
            keys, look = sift.detectAndCompute(grey, None)
            at = np.array([k.pt for k in keys], np.float32).reshape(-1, 2)
            look = np.zeros((0, 128), np.float32) if look is None else look
            depth = depth.cpu().numpy()
            i = np.minimum((at / SMALL).astype(int), np.array(self.small) - 1)
            z = depth[i[:, 1], i[:, 0]]
            ok = (z > 0.2) & (z < 5)
            at, look, z = at[ok], np.sqrt(look[ok] / np.maximum(look[ok].sum(1, keepdims=True), 1e-6)), z[ok]
            ray = np.c_[(at - self.rec.K[:2, 2]) / self.rec.K[[0, 1], [0, 1]], np.ones(len(at))]
            self.at.append(at)
            self.points.append(move(f['T'], ray * z[:, None]).reshape(-1, 3))
            self.looks.append(torch.tensor(look, device='cuda', dtype=torch.float32))


def same_details(a: Scan, b: Scan) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """[(photo of a, photo of b, details in a, details in b)] that look alike and like nothing else."""
    import torch
    out = []
    for j, look in enumerate(b.looks):
        for i, other in enumerate(a.looks):
            if len(look) < 20 or len(other) < 20:
                continue
            like = other @ look.T
            best = like.topk(2, dim=1)
            back = like.argmax(0)
            k = torch.arange(len(other), device='cuda')
            away = (2 - 2 * best.values).clamp(min=0).sqrt()
            ok = (back[best.indices[:, 0]] == k) & (away[:, 0] < 0.8 * away[:, 1])
            if int(ok.sum()) >= 8:
                out.append((i, j, k[ok].cpu().numpy(), best.indices[ok, 0].cpu().numpy()))
    return out


def vote(p: np.ndarray, q: np.ndarray, rng, tries: int = 300, near: float = 0.1):
    """The turn and shift that brings most points q onto their partners p, and which."""
    i, j = rng.integers(0, len(p), (2, tries))
    dp, dq = p[i] - p[j], q[i] - q[j]
    lp, lq = np.linalg.norm(dp[:, :2], axis=1), np.linalg.norm(dq[:, :2], axis=1)
    ok = (np.minimum(lp, lq) > 0.2) & (np.abs(lp - lq) < 0.1) & (np.abs(dp[:, 2] - dq[:, 2]) < 0.1)
    if not ok.any():
        return None, np.zeros(len(p), bool)
    i, dp, dq = i[ok], dp[ok], dq[ok]
    yaw = np.arctan2(dp[:, 1], dp[:, 0]) - np.arctan2(dq[:, 1], dq[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    turned = np.stack([c[:, None] * q[:, 0] - s[:, None] * q[:, 1],
                       s[:, None] * q[:, 0] + c[:, None] * q[:, 1],
                       np.broadcast_to(q[:, 2], (len(c), len(q)))], 2)
    shift = p[i] - turned[np.arange(len(i)), i]
    good = np.linalg.norm(turned + shift[:, None] - p, axis=2) < near
    k = good.sum(1).argmax()
    if good[k].sum() < 3:
        return None, good[k]
    T = fit(p[good[k]], q[good[k]])
    return T, np.linalg.norm(move(T, q) - p, axis=1) < near


def by_photos(a: Scan, b: Scan) -> Optional[Dict]:
    """b -> a from the details that photos of both have in common."""
    rng = np.random.default_rng(0)
    pairs = same_details(a, b)
    votes = []
    for i, j, ka, kb in pairs:
        T, ok = vote(a.points[i][ka], b.points[j][kb], rng)
        if T is not None and ok.sum() >= 8 and abs(T[2, 3]) < 0.3:
            votes.append((int(ok.sum()), T))
    if not votes:
        return None
    votes.sort(key=lambda v: -v[0])
    P = np.concatenate([a.points[i][ka] for i, _, ka, _ in pairs])
    Q = np.concatenate([b.points[j][kb] for _, j, _, kb in pairs])
    pair = np.repeat(np.arange(len(pairs)), [len(x[2]) for x in pairs])

    def agree(T, near):
        ok = np.linalg.norm(move(T, Q) - P, axis=1) < near
        count = np.bincount(pair[ok], minlength=len(pairs))
        return ok & (count[pair] >= 8), count
    T = max((T for _, T in votes[:60]), key=lambda T: agree(T, 0.15)[0].sum())
    for near in (0.15, 0.1, 0.1):
        ok, count = agree(T, near)
        if not ok.any():
            return None
        T = fit(P[ok], Q[ok])
    best = [(pairs[k][0], pairs[k][1], int(count[k])) for k in np.argsort(-count) if count[k] >= 8]
    return {'T': T, 'pairs': best, 'details': int(ok.sum()),
            'off': float(np.median(np.linalg.norm(move(T, Q[ok]) - P[ok], axis=1)))}


def far_details(s: Scan, step: int) -> List[Tuple[np.ndarray, 'torch.Tensor']]:
    """All details of the photos, also those without a distance: direction from the camera, and look."""
    import torch
    from concurrent.futures import ThreadPoolExecutor

    def find(f):
        grey = cv2.cvtColor(s.rec.decode_photo(f['jpeg']), cv2.COLOR_RGB2GRAY)
        grey = cv2.createCLAHE(3.0, (8, 8)).apply(grey)
        keys, look = cv2.SIFT_create(FAR_DETAILS, contrastThreshold=0.02).detectAndCompute(grey, None)
        if look is None:
            return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
        x = (np.array([k.pt for k in keys]) - s.rec.K[:2, 2]) / s.rec.K[[0, 1], [0, 1]]
        return x, np.sqrt(look / np.maximum(look.sum(1, keepdims=True), 1e-6)).astype(np.float32)
    with ThreadPoolExecutor(8) as pool:
        return [(x, torch.tensor(look, device='cuda').half()) for x, look in pool.map(find, s.photos[::step])]


def by_directions(a: Scan, b: Scan) -> Optional[Dict]:
    """b -> a from details of any distance. Seen from two places, the directions to the same thing and the way
    between the places lie in one plane. Each path is in metres, so many such pairs tell the shift, too."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.optimize import least_squares
    step = int(np.ceil(np.sqrt(len(a.photos) * len(b.photos) / FAR_PAIRS)))
    da, db = far_details(a, step), far_details(b, step)
    pixel, pairs = 1 / a.rec.K[0, 0], []

    def motion(pair):
        i, j, m = pair
        x, y = db[j][0][m[:, 1]], da[i][0][m[:, 0]]
        if len(m) < 20:
            return None
        E, ok = cv2.findEssentialMat(x, y, np.eye(3), cv2.USAC_MAGSAC, 0.999, pixel, 1000)
        if E is None or E.shape != (3, 3) or ok.sum() < 20 or ok.mean() < 0.3:
            return None
        _, R, _, _ = cv2.recoverPose(E, x, y, np.eye(3), mask=ok.copy())
        # turn of b's map in a's map, as this pair says. Both are level
        M = a.photos[i * step]['T'][:3, :3] @ R @ b.photos[j * step]['T'][:3, :3].T
        if M[2, 2] < np.cos(0.1):
            return None
        ok = ok.ravel() > 0
        return i * step, j * step, y[ok], x[ok], np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
    with ThreadPoolExecutor(8) as pool:
        for i in range(len(da)):
            found = [(i, j, alike(da[i][1], db[j][1])) for j in range(len(db))]
            pairs += [x for x in pool.map(motion, found) if x]
    if len(pairs) < 5:
        return None

    def rays(s, k, x):
        d = np.c_[x, np.ones(len(x))] @ s.photos[k]['T'][:3, :3].T
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    A = np.concatenate([rays(a, i, y) for i, _, y, _, _ in pairs])
    B = np.concatenate([rays(b, j, x) for _, j, _, x, _ in pairs])
    pair = np.repeat(np.arange(len(pairs)), [len(x[2]) for x in pairs])
    eye_a = np.array([a.photos[x[0]]['T'][:3, 3] for x in pairs])[pair]
    eye_b = np.array([b.photos[x[1]]['T'][:3, 3] for x in pairs])[pair]
    yaws = np.array([x[4] for x in pairs])

    def off(x):                                 # pixels from the plane
        T = pose(x[0], x[1:])
        d, v = move(T, eye_b) - eye_a, B @ T[:3, :3].T
        n = np.cross(d, v)
        return np.einsum('ij,ij->i', A, n) / np.maximum(np.linalg.norm(n, axis=1), 1e-3) / pixel

    def many(x):                                # not more say for a pair because it has more details
        return np.r_[off(x) * weight, x[3] / 0.05]
    weight = 1 / np.sqrt(np.bincount(pair)[pair] / 20)
    # the turn that most pairs agree on; with it the shift follows from linear equations
    yaw = max(yaws, key=lambda y: np.sum(np.cos(yaws - y) > np.cos(0.05)))
    c = np.cross(B @ pose(yaw, 0)[:3, :3].T, A)
    rest, w = np.einsum('ij,ij->i', c, move(pose(yaw, 0), eye_b) - eye_a), np.ones(len(c))
    for _ in range(30):
        t = np.linalg.solve((c.T * w) @ c + np.diag([1e-9, 1e-9, 1e-2 * w.sum()]), -(c.T * w) @ rest)
        w = 1 / (1 + ((c @ t + rest) / 0.01) ** 2)
    best = least_squares(many, [yaw, *t], loss='cauchy', f_scale=2.0, x_scale=[0.01, 0.1, 0.1, 0.1])
    x, good = best.x, np.abs(off(best.x)) < 4
    count = np.bincount(pair[good], minlength=len(pairs))
    fits = np.nonzero((count >= 15) & (count > 0.5 * np.bincount(pair)))[0]
    say = np.linalg.inv(best.jac.T @ best.jac + 1e-9 * np.eye(4))
    # the details of a pair, and pairs of neighbours, are wrong together
    sure = float(np.sqrt(np.linalg.eigvalsh(say[1:3, 1:3])[-1]) * 2 * np.sqrt(20))
    LOG.info('  far away details: %d pairs of photos, %d of them fit together; the shift is known to %.0f cm',
             len(pairs), len(fits), 100 * sure)
    if len(fits) < 5 or len(fits) < 0.5 * len(pairs) or sure > 0.5:
        return None
    k = int(np.argmax(count))
    here, there = ((x * s.rec.K[[0, 1], [0, 1]] + s.rec.K[:2, 2])[good[pair == k]]
                   for s, x in ((a, pairs[k][2]), (b, pairs[k][3])))
    return {'T': pose(x[0], x[1:]), 'lines': (here, there),
            'pairs': [(pairs[k][0], pairs[k][1], int(count[k])) for k in fits[np.argsort(-count[fits])]]}


def icp(a: Scan, b: Scan, T: np.ndarray, start: float = 0.3) -> np.ndarray:
    """Moves b's surfaces exactly onto those of a: turn around the vertical and shift."""
    tree = cKDTree(a.p)
    pick = np.random.default_rng(0).choice(len(b.p), min(len(b.p), 40000), replace=False)
    q0, m0 = b.p[pick], b.n[pick]
    for near in np.r_[np.geomspace(start, 0.05, 15), np.full(10, 0.05)]:
        q, m = move(T, q0), m0 @ T[:3, :3].T
        dist, i = tree.query(q, distance_upper_bound=near)
        ok = np.isfinite(dist)
        ok[ok] = np.einsum('ij,ij->i', a.n[i[ok]], m[ok]) > 0.7
        if ok.sum() < 100:
            return T
        q, p, n = q[ok], a.p[i[ok]], a.n[i[ok]]
        c = q.mean(0)
        r = np.einsum('ij,ij->i', p - q, n)
        J = np.c_[n[:, 1] * (q[:, 0] - c[0]) - n[:, 0] * (q[:, 1] - c[1]), n]
        w = 1 / (1 + (r / 0.02) ** 2)
        x = np.linalg.solve(J.T @ (J * w[:, None]) + 1e-6 * np.eye(4), J.T @ (w * r))
        D = pose(x[0], 0)
        D[:3, 3] = c + x[1:] - D[:3, :3] @ c
        T = D @ T
    return T


def slide(a: Scan, b: Scan, T: np.ndarray, far: float = 1.0) -> np.ndarray:
    """Things far away tell the shift only roughly, and long fences or walls lie on each other wherever they are
    along their length. Posts, gates and corners tell it exactly: every shift up to this far is tried with what
    stands upright, and the best one is fitted."""
    def upright(s):
        ok = (np.abs(s.n[:, 2]) < 0.4) & (s.p[:, 2] > 0.3) & (s.p[:, 2] < 2.2)
        return s.p[ok], s.n[ok]
    (pa, na), (pb, nb) = upright(a), upright(b)
    near = cKDTree(pa[:, :2]).query(move(T, pb)[:, :2], distance_upper_bound=far + 0.5)[0]
    pb, nb = pb[np.isfinite(near)], nb[np.isfinite(near)]
    if min(len(pa), len(pb)) < 200:
        return T
    pick = np.random.default_rng(0).permutation(len(pb))[:6000]
    pb, nb, tree = pb[pick], nb[pick], cKDTree(pa)
    middle = move(T, pb).mean(0)

    def fits(M, wide):
        d, i = tree.query(move(M, pb), distance_upper_bound=3 * wide)
        ok = np.isfinite(d)
        same = np.zeros(len(d))
        same[ok] = np.exp(-(d[ok] / wide) ** 2) * (np.einsum(
            'ij,ij->i', na[i[ok]], nb[ok] @ M[:3, :3].T) > 0.7)
        return same.mean()

    def shifted(x, y, yaw):                     # turned around the middle of what both have
        D = pose(yaw, 0)
        D[:3, 3] = middle + [x, y, 0] - D[:3, :3] @ middle
        return D @ T
    steps = np.arange(-far, far + 0.01, 0.1)
    tries = [(x, y, yaw) for x in steps for y in steps for yaw in np.radians((-2, 0, 2))]
    tries.sort(key=lambda t: -fits(shifted(*t), 0.1))
    best = tries[0]
    for size in (0.05, 0.025, 0.01):
        turn = size / 3
        best = max(((best[0] + i * size, best[1] + j * size, best[2] + k * turn)
                    for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)),
                   key=lambda t: fits(shifted(*t), 0.06))
    before, now = fits(T, 0.06), fits(shifted(*best), 0.06)
    LOG.info('  upright things: moved by %.0f cm, %.1f deg; %.0f %% -> %.0f %% of them fit',
             100 * np.hypot(*best[:2]), np.degrees(best[2]), 100 * before, 100 * now)
    return shifted(*best) if now > before else T


def check(a: Scan, b: Scan, T: np.ndarray) -> Dict:
    """What the photos of one see of its own map and of the other one's: the same?"""
    import torch
    same = different = pixels = 0
    offs = []
    for x, y, M in ((a, b, invert(T)), (b, a, T)):
        for k in range(0, len(x.photos), max(1, len(x.photos) // 40)):
            mine, other = x.depth[k], y.see(M @ x.photos[k]['T'])
            both = (mine > 0.2) & (mine < 4)
            pixels += int(both.sum())
            both &= (other > 0.2) & (other < 5)
            d = (mine - other)[both].abs()
            same += int((d < 0.1).sum())
            different += int((d > 0.25).sum())
            offs.append(d[d < 0.1])
    offs = torch.cat(offs)
    return {'agree': same / max(1, same + different), 'overlap': (same + different) / max(1, pixels),
            'off': float(offs.median()) if len(offs) else 1.0}


def by_shape(a: Scan, b: Scan, step: float = 0.1) -> List[np.ndarray]:
    """The best few guesses b -> a from walls and tall furniture seen from above."""
    def upright(s):
        ok = (np.abs(s.n[:, 2]) < 0.3) & (s.p[:, 2] > 0.3) & (s.p[:, 2] < 2.2)
        return s.p[ok, :2], np.arctan2(s.n[ok, 1], s.n[ok, 0])
    (pa, na), (pb, nb) = upright(a), upright(b)
    if min(len(pa), len(pb)) < 200:
        return []
    r = np.linalg.norm(pb, axis=1).max() + 0.3
    lo = pa.min(0) - r
    size = np.ceil((pa.max(0) + r - lo) / step).astype(int) + 1

    def picture(p, n, lo, size):     # one layer per direction that the surfaces face
        out = np.zeros((4, *size), np.float32)
        i = np.floor((p - lo) / step).astype(int)
        out[np.floor((n + np.pi / 4) / (np.pi / 2)).astype(int) % 4, i[:, 0], i[:, 1]] = 1
        return np.array([cv2.GaussianBlur(x, (3, 3), 0) for x in out])
    A = picture(pa, na, lo, size)
    m = 2 * int(np.ceil(r / step)) + 1
    found = []
    for yaw in np.radians(np.arange(0, 360, 3)):
        R = pose(yaw, 0)[:2, :2]
        B = picture(pb @ R.T, nb + yaw, np.array([-m * step / 2] * 2), (m, m))
        fits = sum(fftconvolve(x, y[::-1, ::-1], mode='same') for x, y in zip(A, B))
        for _ in range(3):
            i = np.unravel_index(fits.argmax(), fits.shape)
            found.append((fits[i], pose(yaw, [*(lo + (np.array(i) + 0.5) * step), 0])))
            fits[max(0, i[0] - 5):i[0] + 6, max(0, i[1] - 5):i[1] + 6] = 0
    found.sort(key=lambda x: -x[0])
    out = []
    for _, T in found:
        if all(np.linalg.norm(T[:2, 3] - o[:2, 3]) > 0.3
               or np.arccos(np.clip(T[0, :2] @ o[0, :2], -1, 1)) > 0.15 for o in out):
            out.append(T)
    return out[:12]


def ties(a: Scan, b: Scan, T: np.ndarray) -> List[Dict]:
    """Where a photo of a and one of b see the same: the measured pose of one camera from the other.
    a and b may be the same recording, then only photos taken at another time count."""
    rng, out = np.random.default_rng(1), []
    for i, j, ka, kb in same_details(a, b):
        fa, fb = a.photos[i], b.photos[j]
        if a is b and fb['stamp'] - fa['stamp'] < 15:
            continue
        p, q = a.points[i][ka], b.points[j][kb]
        V, ok = vote(p, q, rng, near=0.06)
        if V is None or ok.sum() < 15 or np.ptp(p[ok], 0).max() < 0.4:
            continue
        # details that look alike but lie elsewhere: too far from what all photos together say
        eye = fb['T'][:3, 3]
        turn = V[:2, :2] @ T[:2, :2].T
        if np.linalg.norm((move(V, eye) - move(T, eye))[:2]) > 0.4 or turn[0, 0] < np.cos(0.2):
            continue
        V[2, 3] = T[2, 3]                       # the robot drives on the floor
        out.append({'a': i, 'b': j, 'Z': invert(fa['T']) @ V @ fb['T'], 'n': int(ok.sum())})
    return out


def bend(scans: List[Scan], frames: List[np.ndarray], tied: List[Tuple[int, int, List[Dict]]]):
    """All paths in one pose graph, each only as stiff as its odometry, tied together at the photos
    that see the same. Returns the poses of the depth images per scan, in the common frame."""
    start = np.cumsum([1] + [len(s.nodes) for s in scans])
    T = np.concatenate([np.eye(4)[None]] + [F @ s.poses for F, s in zip(frames, scans)])
    I, J, Z, sigma = [], [], [], []
    for s, first in zip(scans, start):
        n = len(s.nodes)
        k = np.arange(first, first + n)
        for gap, extra in ((1, 0.003), (25, 0.02)):
            i, j = k[:-gap], k[gap:]
            step = _inv(T[i]) @ T[j]
            way = np.linalg.norm(step[:, :3, 3], axis=1)
            turn = np.arccos(np.clip((np.trace(step[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1))
            I.append(i), J.append(j), Z.append(step)
            sigma.append(np.stack([extra + 0.05 * way, 0.5 * extra + 0.04 * turn], 1))
        I.append(np.zeros(n, int)), J.append(k), Z.append(T[k])
        sigma.append(np.tile([0.5, 0.3], (n, 1)))
    fixed = sum(map(len, I))
    stamps = [np.array([n['stamp'] for n in s.nodes]) for s in scans]

    def node(s, photo):                         # the depth image next to it, and the way from there
        k = int(np.abs(stamps[s] - scans[s].photos[photo]['stamp']).argmin())
        return start[s] + k, invert(scans[s].poses[k]) @ scans[s].photos[photo]['T']
    for a, b, found in tied:
        for t in found:
            (i, A), (j, B) = node(a, t['a']), node(b, t['b'])
            I.append([i]), J.append([j]), Z.append((A @ t['Z'] @ invert(B))[None])
            sigma.append(np.array([[0.04, 0.02]]) * np.sqrt(1 + 30 / t['n']))
    I, J, Z, sigma = (np.concatenate(x) for x in (I, J, Z, sigma))
    first = T.copy()
    for _ in range(6):                          # ties that don't fit to the others lose their say
        off = np.linalg.norm((_inv(Z) @ _inv(T[I]) @ T[J])[:, :3, 3], axis=1)
        loose = np.sqrt(1 + (off / 0.06) ** 2)
        loose[:fixed] = 1
        T = solve_graph(first, I, J, Z, sigma * loose[:, None])
    LOG.info('%d ties between photos, off by %.1f cm (median) before, %.1f cm after; the paths were bent '
             'by %.1f cm (median), %.1f cm (max)', len(I) - fixed,
             100 * np.median(np.linalg.norm((_inv(Z) @ _inv(first[I]) @ first[J])[fixed:, :3, 3], axis=1)),
             100 * np.median(off[fixed:]), *(100 * f(np.linalg.norm((T - first)[1:, :3, 3], axis=1))
                                             for f in (np.median, np.max)))
    return [T[k:k + len(s.nodes)] for k, s in zip(start, scans)]


def again(s: Scan, poses: np.ndarray) -> Scan:
    """The same recording with other poses."""
    stamps = np.array([n['stamp'] for n in s.nodes])
    photos = []
    for f in s.photos:
        k = int(np.abs(stamps - f['stamp']).argmin())
        photos.append({**f, 'T': poses[k] @ invert(s.poses[k]) @ f['T']})
    return Scan(s.rec, s.nodes, poses, photos, details=False)


def match(a: Scan, b: Scan) -> Optional[Dict]:
    """b -> a, or None if they don't show the same place."""
    found = by_photos(a, b)
    if found and len(found['pairs']) >= 5:
        T = icp(a, b, found['T'], 0.15)
        seen = check(a, b, T)
        if seen['agree'] < 0.35 or seen['overlap'] < 0.03:      # flat ground pulled it away?
            T, seen = found['T'], check(a, b, found['T'])
        if seen['agree'] >= 0.35:
            return {'T': T, 'by': 'photos', 'pairs': found['pairs'], **seen}
    LOG.info('  the photos have too little in common nearby, trying what they show far away')
    found = by_directions(a, b)
    if found:
        T = icp(a, b, slide(a, b, found['T']), 0.1)
        seen = check(a, b, T)
        if seen['agree'] >= 0.35 and seen['overlap'] >= 0.03:
            return {**found, 'T': T, 'by': 'photos', **seen}
    LOG.info('  that is not enough either, trying the shape of the walls')
    tries = sorted(((check(a, b, T), T) for T in (icp(a, b, T) for T in by_shape(a, b))),
                   key=lambda x: -x[0]['agree'])
    if not tries:
        return None
    seen, T = tries[0]
    # rooms are alike: it has to fit well, and nowhere else nearly as well
    others = [c['agree'] for c, o in tries[1:] if np.linalg.norm(o[:2, 3] - T[:2, 3]) > 0.3
              or o[0, :2] @ T[0, :2] < np.cos(0.1)]
    if seen['agree'] < 0.55 or seen['overlap'] < 0.3 or others and max(others) > 0.8 * seen['agree']:
        return None
    return {'T': T, 'by': 'shape', 'pairs': [], **seen}


def picture(a: Scan, b: Scan, T: np.ndarray, pairs: List, file: Path, seen=None):
    """The best pair of photos side by side, with lines between the details they have in common."""
    i, j, _ = pairs[0]
    if seen is None:
        ka, kb = next(x[2:] for x in same_details(a, b) if x[:2] == (i, j))
        ok = np.linalg.norm(move(T, b.points[j][kb]) - a.points[i][ka], axis=1) < 0.12
        seen = a.at[i][ka[ok]], b.at[j][kb[ok]]
    both = np.hstack([s.rec.decode_photo(s.photos[k]['jpeg']) for s, k in ((a, i), (b, j))])[..., ::-1]
    both = both.copy()
    for k in range(0, len(seen[0]), max(1, len(seen[0]) // 40)):
        p = seen[0][k].astype(int)
        q = seen[1][k].astype(int) + [a.rec.size[0], 0]
        cv2.line(both, tuple(map(int, p)), tuple(map(int, q)), (90, 230, 120), 2, cv2.LINE_AA)
        for x in (p, q):
            cv2.circle(both, tuple(map(int, x)), 5, (90, 230, 120), -1, cv2.LINE_AA)
    cv2.imwrite(str(file), cv2.resize(both, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def run(work: Path, folder: Path, ids: List[str]):
    """Matches the recordings and writes merge.json, match.ply and match_*.jpg to the folder."""
    from .export import write_cloud
    ids = sorted(set(ids))
    if len(ids) < 2:
        raise SystemExit('Choose at least two recordings to merge')
    scans, read = [], []
    for k, name in enumerate(ids):
        LOG.info('== Reading %s (%d of %d)', name, k + 1, len(ids))
        rec = Recording(work / name / 'bag')
        if read and not same_camera(read[0][0], rec):
            raise SystemExit(f'{name} was recorded with another depth camera or resolution than {ids[0]}')
        nodes, poses, loops = camera_path(rec)
        read.append((rec, nodes, poses, loops, *refine(rec, nodes, poses)))
    # the same camera has the same error; without the path of the SLAM it can't be told
    sure = [x for x in read if x[3]]
    error = float(np.median([x[5] for x in sure or read]))
    for name, (rec, nodes, poses, _, fitted, own) in zip(ids, read):
        if abs(own - error) > 0.001:
            LOG.info('%s again with %.1f cm at 1 m, as in the other recordings', name, 100 * error)
            fitted, _ = refine(rec, nodes, poses, error=error)
        rec.depth_error = error
        scans.append(Scan(rec, nodes, fitted, posed_photos(rec, nodes, fitted)))
    edges = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            LOG.info('== Comparing %s with %s', ids[a], ids[b])
            m = match(scans[a], scans[b])
            if m is None:
                LOG.info('  no match')
                continue
            LOG.info('  match by %s: %d pairs of photos, %.0f %% of what both see is the same',
                     m['by'], len(m['pairs']), 100 * m['agree'])
            edges.append({'a': a, 'b': b, **m})
    # the largest group that hangs together, from its longest recording on along the best matches
    frames: Dict[int, np.ndarray] = {}
    for first in sorted(range(len(ids)), key=lambda k: -len(scans[k].photos)):
        group = {first: np.eye(4)}
        while True:
            ways = [(e['agree'] * min(1, e['overlap'] / 0.3), i) for i, e in enumerate(edges)
                    if (e['a'] in group) != (e['b'] in group)]
            if not ways:
                break
            e = edges[max(ways)[1]]
            if e['a'] in group:
                group[e['b']] = group[e['a']] @ e['T']
            else:
                group[e['a']] = group[e['b']] @ invert(e['T'])
        if len(group) > len(frames):
            frames = group
    if len(frames) < 2:
        raise SystemExit('No match: these recordings do not seem to show the same place. They need a part '
                         'of the room in common, best seen from a similar direction')
    use = sorted(frames, key=lambda k: scans[k].nodes[0]['stamp'])
    left = [ids[k] for k in range(len(ids)) if k not in frames]
    edges = [e for e in edges if e['a'] in frames]
    for name in left:
        LOG.warning('%s matches none of the others and is left out', name)

    LOG.info('== Joining the paths')
    tied = [(use.index(e['a']), use.index(e['b']),
             ties(scans[e['a']], scans[e['b']], invert(frames[e['a']]) @ frames[e['b']])) for e in edges]
    tied += [(k, k, ties(scans[i], scans[i], np.eye(4))) for k, i in enumerate(use)]
    rigid = [again(scans[i], frames[i] @ scans[i].poses) for i in use]
    poses = [s.poses for s in rigid]
    for n, e in enumerate(edges):
        if e['pairs']:
            picture(scans[e['a']], scans[e['b']], e['T'], e['pairs'], folder / f'match_{n}.jpg',
                    e.get('lines'))

    def fits(group):
        return [check(group[use.index(e['a'])], group[use.index(e['b'])], np.eye(4)) for e in edges]
    final, seen = rigid, fits(rigid)
    if any(found for *_, found in tied):
        bent = bend([scans[i] for i in use], [frames[i] for i in use], tied)
        moved = [again(scans[i], T) for i, T in zip(use, bent)]
        now = fits(moved)
        better = np.mean([x['agree'] - y['agree'] for x, y in zip(now, seen)])
        LOG.info('Both see the same: %.1f %% -> %.1f %%', 100 * np.mean([x['agree'] for x in seen]),
                 100 * np.mean([x['agree'] for x in now]))
        if better > -0.01:
            final, seen, poses = moved, now, bent

    light = np.array([0.3, 0.5, 0.81])
    write_cloud(folder / 'match.ply', np.concatenate([s.p for s in final]), np.concatenate(
        [np.array(COLORS[k % len(COLORS)]) * (0.45 + 0.55 * np.abs(s.n @ light))[:, None]
         for k, s in enumerate(final)]))
    state = json.loads((folder / 'merge.json').read_text()) if (folder / 'merge.json').exists() else {}
    state.update(sources=ids, left_out=left, depth_error=round(error, 5), recordings=[
        {'id': ids[i], 'color': COLORS[k % len(COLORS)],
         'T': np.round(frames[i], 6).tolist(), 'stamps': [n['stamp'] for n in scans[i].nodes],
         'poses': np.round(poses[k], 6).tolist()} for k, i in enumerate(use)],
        matches=[{'a': ids[e['a']], 'b': ids[e['b']], 'by': e['by'], 'pairs': len(e['pairs']),
                  'agree': round(c['agree'], 3), 'overlap': round(c['overlap'], 3),
                  'picture': f'match_{n}.jpg' if e['pairs'] else None}
                 for n, (e, c) in enumerate(zip(edges, seen))])
    (folder / 'merge.json').write_text(json.dumps(state))
    LOG.info('Matched: %s', ', '.join(ids[i] for i in use))


def same_camera(a: Recording, b: Recording) -> bool:
    x, y = a.depth_info, b.depth_info
    return (x.width, x.height) == (y.width, y.height) and a.size == b.size \
        and np.allclose(x.k, y.k, atol=3)


class Photo(bytes):
    """A JPEG that knows its recording: each has its own lens correction."""

    rec: Recording


class Merged:
    """Several matched recordings that read like one, see bagdata.Recording."""

    def __init__(self, folder: Path, max_photos: Optional[int] = None, distances: str = 'camera'):
        if distances != 'camera':
            raise SystemExit('Merged scans can only use the distances of the camera')
        self.distances = distances
        data = json.loads((folder / 'merge.json').read_text())
        if not data.get('recordings'):
            raise SystemExit('These recordings are not matched yet')
        self.parts = [Recording(folder.parent / r['id'] / 'bag', max_photos=max_photos)
                      for r in data['recordings']]
        self.frames = [np.array(r['T']) for r in data['recordings']]
        self.solved = [(r['stamps'], np.array(r['poses'])) for r in data['recordings']]
        self.depth_error = 0.0
        self.known_error = data.get('depth_error')      # merged by an older version: not known
        first = self.parts[0]
        self.depth_info, self.color_info = first.depth_info, first.color_info
        self.size, self.K, self.fixed = first.size, first.K, first.fixed
        for rec in self.parts[1:]:              # all photos as if taken with the same lens
            info = rec.color_info
            rec.maps = cv2.initUndistortRectifyMap(np.array(info.k, float).reshape(3, 3),
                                                   np.array(info.d, float), None, self.K, self.size,
                                                   cv2.CV_32FC1)
            rec.K = self.K

    def camera_path(self):
        nodes = []
        for rec, F, (stamps, _) in zip(self.parts, self.frames, self.solved):
            mine = rec.nodes(only=stamps)
            if [n['stamp'] for n in mine] != stamps:
                raise SystemExit('A recording has changed since the match: match them again')
            nodes += [{**n, 'live': F @ n['live']} for n in mine]
        return nodes, np.concatenate([T for _, T in self.solved]), True

    def posed_photos(self, nodes: List[Dict], poses: np.ndarray) -> List[Dict]:
        out, k = [], 0
        for rec, (stamps, _) in zip(self.parts, self.solved):
            n = len(stamps)
            for f in posed_photos(rec, nodes[k:k + n], poses[k:k + n]):
                f['jpeg'] = Photo(f['jpeg'])
                f['jpeg'].rec = rec
                out.append(f)
            k += n
        return out

    def depth_images(self, stamps) -> Iterator[Tuple[float, np.ndarray]]:
        for rec, (mine, _) in zip(self.parts, self.solved):
            for stamp, depth in rec.depth_images(set(mine).intersection(stamps)):
                yield stamp, nearer(depth, self.depth_error)

    @staticmethod
    def decode_photo(jpeg: Photo) -> np.ndarray:
        return jpeg.rec.decode_photo(jpeg)
