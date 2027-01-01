"""Makes the camera path fit to what the depth camera saw.

The path of the SLAM comes from a 2D lidar and the wheels. It is right to a few centimetres, but then
the same table leg lies in another place each time it is seen, and averaging all depth images wipes it
out. So the depth images themselves are compared: the surface in one image has to lie on the surface
in every other image that shows it. All poses are solved together, held by the odometry between them
and by the path of the SLAM, so a long way without a second look stays as it was.

Photos see much further than the depth images, and when the robot turns they know how far better than its
wheels. Where they show the same things they are solved together with the rest, see visual.py.

Two errors of the camera itself are measured on the way: how it is turned from its description (the
floor has to be level), and how much too far it measures (a stereo camera's error grows with the
square of the distance): with it the way of the camera gets longer than the lidar says.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from .bagdata import nearer
from .geometry import rotation_angle
from .path import _inv, errors, moved_by
from .upright import fit as upright_fit, terms as upright_terms, Upright
from .visual import GATES as PIXELS, Seen

LOG = logging.getLogger('envrec.refine')
WIDTH = 212                 # points per row that are kept of a depth image
MOVE, TURN = 0.08, 4.0      # m, deg between the images that are compared
SPEED = 25.0                # deg/s, faster ones are blurred and their time is too inexact
NEXT = (1, 2, 4, 8)         # images right after are compared, and
AGAIN = 10                  # as many that saw the same place at another time
AGAIN_BACK = 10             # and as many that saw it from another side
POINTS = 300                # per pair of images
MOST_IMAGES = 12000         # 180 kB each on the GPU
QUICK_IMAGES = 2500         # without the photos
MOST_ERROR = 0.03           # 1/m, more can't be the camera
FREE, TOO_FAR = 0.2, 0.5     # m, usual error of the path of the SLAM, and more than it ever is
FLOORS = 200                # images in which the floor is looked for as a plane, if its dots are too rough
PHOTOS_SAY = 0.5            # m, usual error of the path of the SLAM where photos hold the poses together
MOST_PHOTOS = 6000          # 0.5 MB each on the GPU
LEVEL = (0.015, 0.006, 0.006)       # m, rad, rad: how much the robot goes up and down and leans indoors,
GO_ON = 4                   # round to start with when only some more is known
BUMPY = (0.05, 0.015, 0.015)        # and as much as photos may find
GATES = (0.30, 0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.08)   # m, further apart is something else
WIDE = (0.5, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08)    # with photos: they keep it on track


def tensor(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32, device='cuda')


class Images:
    """Small depth images with normals on the GPU."""

    def __init__(self, rec, stamps: np.ndarray):
        info, self.stamps = rec.depth_info, stamps
        self.step = max(1, info.width // WIDTH)
        K = np.array(info.k, float).reshape(3, 3)
        self.f, self.c = tensor(K[[0, 1], [0, 1]]), tensor(K[:2, 2])
        self.w, self.h = -(-info.width // self.step), -(-info.height // self.step)
        v, u = torch.meshgrid(torch.arange(info.height, device='cuda'),
                              torch.arange(info.width, device='cuda'), indexing='ij')
        ray = torch.stack([(u - self.c[0]) / self.f[0], (v - self.c[1]) / self.f[1],
                           torch.ones_like(u)], -1)
        self.ray = ray[::self.step, ::self.step].reshape(-1, 3)
        at = {t: k for k, t in enumerate(stamps)}
        n = self.w * self.h
        self.z = torch.zeros((len(stamps), n), device='cuda')
        self.normal = torch.zeros((len(stamps), n, 3), dtype=torch.int8, device='cuda')
        self.rough = {}             # some with all their dots, also where the surface is not smooth
        for stamp, depth in rec.depth_images(at):
            z = tensor(depth)
            p, r = ray * z[..., None], 4
            a, b = torch.zeros_like(p), torch.zeros_like(p)
            a[:, r:-r] = p[:, 2 * r:] - p[:, :-2 * r]
            b[r:-r] = p[2 * r:] - p[:-2 * r]
            m = torch.cross(a, b, dim=-1)
            size = m.norm(dim=-1)
            # not across the edge of a thing
            far = 0.15 * z.clamp(min=0.3)
            ok = (z > 0.25) & (z < 4) & (size > 1e-9) & (a.norm(dim=-1) < far) & (b.norm(dim=-1) < far)
            for axis in (0, 1):
                for s in (-r, r):
                    ok &= torch.roll(z, s, axis) > 0
            m = m / size.clamp(min=1e-9)[..., None]
            k = at[stamp]
            small = slice(None, None, self.step)
            self.z[k] = (z * ok)[small, small].flatten()
            if k % max(1, len(stamps) // FLOORS) == 0:
                self.rough[k] = torch.where((z > 0.25) & (z < 4), z, 0)[small, small].flatten().clone()
            self.normal[k] = torch.round(m * 127)[small, small].reshape(-1, 3).to(torch.int8)

    def points(self, k: torch.Tensor, i: torch.Tensor):
        z = self.z[k, i]
        n = self.normal[k, i].float()
        return self.ray[i] * z[..., None], n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6), z

    def compare(self, T: np.ndarray, a: np.ndarray, b: np.ndarray, gate: float, seed: int = 0):
        """Points of image a on image b: distance r from its surface, how r changes when a and b
        move (Ja, Jb), and the weight of each, per pair of images."""
        g = torch.Generator('cuda').manual_seed(seed)
        A, B = torch.tensor(a, device='cuda'), torch.tensor(b, device='cuda')
        M = tensor(_inv(T[b]) @ T[a])
        i = torch.randint(self.w * self.h, (len(a), 2 * POINTS), generator=g, device='cuda')
        p, n, z = self.points(A[:, None].expand_as(i), i)
        q = torch.einsum('kij,knj->kni', M[:, :3, :3], p) + M[:, None, :3, 3]
        turned = torch.einsum('kij,knj->kni', M[:, :3, :3], n)
        uv = torch.round((q[..., :2] / q[..., 2:].clamp(min=1e-3) * self.f + self.c) / self.step).long()
        ok = (z > 0) & (q[..., 2] > 0.25) & (uv >= 0).all(-1) & (uv[..., 0] < self.w) & (uv[..., 1] < self.h)
        there = uv[..., 1].clamp(0, self.h - 1) * self.w + uv[..., 0].clamp(0, self.w - 1)
        s, m, zs = self.points(B[:, None].expand_as(i), there)
        ok &= (zs > 0) & ((turned * m).sum(-1) > 0.8) & ((q - s).norm(dim=-1) < 1.5 * gate)
        r = ((q - s) * m).sum(-1)
        ok &= r.abs() < gate
        back = torch.einsum('kji,knj->kni', M[:, :3, :3], m)
        Ja = torch.cat([back, torch.cross(p, back, dim=-1)], -1)
        Jb = -torch.cat([m, torch.cross(q, m, dim=-1)], -1)
        noise = 0.01 + 0.004 * z ** 2
        return r, Ja, Jb, ok, noise, (z > 0).sum(1)


def tilt(images: Images, T: np.ndarray) -> Tuple[np.ndarray, int]:
    """The camera is never mounted exactly as its description says: the turn of the camera that makes
    the floor flat and level."""
    rows, up = [], tensor(T[:, 2, :3])
    g = torch.Generator('cuda').manual_seed(0)
    for k in range(len(T)):
        i = torch.randint(images.w * images.h, (600,), generator=g, device='cuda')
        p, n, z = images.points(torch.full_like(i, k), i)
        h = p @ up[k] + float(T[k, 2, 3])
        ok = (z > 0) & (z < 3) & ((n @ up[k]).abs() > 0.97) & (h.abs() < 0.03 + 0.05 * z)
        if ok.sum() >= 30:
            turn = torch.cross(p[ok], up[k].expand(int(ok.sum()), 3), dim=-1)
            rows.append(torch.cat([turn, h[ok, None]], 1).cpu().numpy())
    if len(rows) < 20:
        return np.zeros(3), len(rows)
    J, h = np.split(np.concatenate(rows).astype(float), [3], 1)
    J, h = np.c_[J, np.ones(len(J))], h[:, 0]            # the last one: height of the floor
    x = np.zeros(4)
    for _ in range(15):
        r = h + J @ x
        w = 1 / (1 + (r / 0.01) ** 2)
        x = np.linalg.solve((J.T * w) @ J + np.diag([1, 1, 1, 1.0]) * 1e-3 * w.sum(), -(J.T * w) @ h)
    return x[:3], len(rows)


def tilt_rough(images: Images, T: np.ndarray, error: float) -> Tuple[np.ndarray, int]:
    """The same where paving or gravel, seen at a flat angle, has no smooth surface: a plane through all dots of
    the floor in each image, and the median of these."""
    g, turns = torch.Generator('cuda').manual_seed(0), []
    for k, z in images.rough.items():
        up, high = tensor(T[k, 2, :3]), float(T[k, 2, 3])
        z = nearer(z, error)
        p = images.ray[z > 0] * z[z > 0, None]
        if len(p) < 500:
            continue
        a = p[torch.randint(len(p), (500, 3), generator=g, device='cuda')]
        m = torch.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0], dim=-1)
        m = m / m.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        m = m * torch.sign(m @ up)[:, None]
        d = -(a[:, 0] * m).sum(-1)                          # height of the camera over the plane
        ok = (m @ up > 0.985) & ((d - high).abs() < 0.5 * high)     # 10 deg
        count = (((m @ p.T + d[:, None]).abs() < 0.02).sum(1) * ok)
        best = int(count.argmax())
        if count[best] < max(300, 0.1 * len(p)):
            continue
        q = p[(p @ m[best] + d[best]).abs() < 0.025]
        q = q - q.mean(0)
        m = torch.linalg.eigh(q.T @ q)[1][:, 0]
        m = m * torch.sign(m @ up)
        # the small turn that brings the measured upright onto that of the description
        turns.append(torch.cross(m, up, dim=-1).cpu().numpy())
    return np.median(turns, axis=0).astype(float) if len(turns) >= 15 else np.zeros(3), len(turns)


def choose(nodes: List[Dict], poses: np.ndarray, most: int = MOST_IMAGES, more: float = 1.0) -> np.ndarray:
    """Images as far apart as MOVE and TURN say, or more times that, or further if they are too many."""
    out = _choose(nodes, poses, more)
    while len(out) > most:
        more *= 1.3
        out = _choose(nodes, poses, more)
    return out


def _choose(nodes: List[Dict], poses: np.ndarray, more: float) -> np.ndarray:
    out = []
    for k, n in enumerate(nodes):
        if n['speed'] <= SPEED and (
                not out or n['stamp'] - nodes[out[-1]]['stamp'] > 5 or n['stamp'] < nodes[out[-1]]['stamp']
                or np.linalg.norm(poses[k][:3, 3] - poses[out[-1]][:3, 3]) > MOVE * more
                or rotation_angle(poses[k][:3, :3].T @ poses[out[-1]][:3, :3]) > np.radians(TURN) * more):
            out.append(k)
    return np.array(out, int)


def few(pairs: np.ndarray, most: int, rng) -> np.ndarray:
    """So many per image: not all of a place where the robot stood for long."""
    pairs = rng.permutation(pairs)
    order = np.argsort(pairs[:, 0], kind='stable')
    first = pairs[order, 0]
    rank = np.arange(len(first)) - np.searchsorted(first, first)
    return pairs[order][rank < most]


def opposite(T: np.ndarray, part: np.ndarray, rng) -> np.ndarray:
    """On the way back the robot looks the other way: fences, walls and the ground between are seen by both."""
    near = cKDTree(T[:, :3, 3] + 1.5 * T[:, :3, 2]).query_pairs(2.0, output_type='ndarray')
    i, j = near.T
    near = near[((j - i > 4 * max(NEXT)) | (part[i] != part[j]))
                & (np.einsum('ni,ni->n', T[i, :3, 2], T[j, :3, 2]) <= 0.4)]
    return few(near, AGAIN_BACK, rng)


def partners(T: np.ndarray, part: np.ndarray, rng, back: bool = False) -> np.ndarray:
    """Pairs of images that may show the same. back: also those that look the other way."""
    n, pairs = len(T), []
    for gap in NEXT:
        i = np.arange(n - gap)
        pairs.append(np.c_[i, i + gap][part[i] == part[i + gap]])
    middle = T[:, :3, 3] + 1.2 * T[:, :3, 2]         # what the camera looks at
    near = cKDTree(middle).query_pairs(1.2, output_type='ndarray')
    if len(near):
        i, j = near.T
        ok = ((j - i > max(NEXT)) | (part[i] != part[j])) & \
            (np.einsum('ni,ni->n', T[i, :3, 2], T[j, :3, 2]) > 0.4)
        pairs.append(few(near[ok], AGAIN, rng))
    if back:
        pairs.append(opposite(T, part, rng))
    pairs = np.concatenate(pairs)
    swap = rng.random(len(pairs)) < 0.5
    pairs[swap] = pairs[swap, ::-1]
    return pairs


def agree(images: Images, T: np.ndarray, pairs: np.ndarray) -> Tuple[float, float]:
    """How far apart the images draw the same surface: median, share of more than 5 cm."""
    off = []
    for k in range(0, len(pairs), 256):
        r, _, _, ok, _, _ = images.compare(T, *pairs[k:k + 256].T, 0.4, seed=1)
        off.append(r[ok].abs().cpu().numpy())
    off = np.concatenate(off) if off else np.zeros(0)         # no pairs: a way without a second look
    return (float(np.median(off)), float((off > 0.05).mean())) if len(off) else (0.0, 0.0)


def longer(old: np.ndarray, new: np.ndarray, part: np.ndarray) -> float:
    """How much longer the ways of the new path are than those of the old one."""
    ratio = []
    for gap in (10, 20, 40):
        same = part[gap:] == part[:-gap]
        a, b = (np.linalg.norm(T[gap:, :2, 3] - T[:-gap, :2, 3], axis=1)[same] for T in (old, new))
        ratio.append(b[a > 0.3] / a[a > 0.3])
    ratio = np.concatenate(ratio)
    return float(np.median(ratio)) if len(ratio) > 50 else 1.0


def solve(images: Images, start: np.ndarray, odom: np.ndarray, part: np.ndarray, free,
          shots: Optional[Seen] = None, error: float = 0.0, use=None, ties=None, begin=None) -> np.ndarray:
    """Moves the poses until the images fit together. free: how far the SLAM may be off, m, for all or
    for each. shots: the photos; use: which of them, all if None. ties: see upright.py.
    begin: a result to go on from."""
    rng = np.random.default_rng(0)
    i = np.nonzero(part[1:] == part[:-1])[0]
    j = i + 1
    step = _inv(_inv(odom[i]) @ odom[j])
    way = np.linalg.norm(step[:, :3, 3], axis=1)
    angle = Rotation.from_matrix(step[:, :3, :3]).magnitude()
    # wheels slip when the robot turns. The photos know better how far
    slip = 0.03 if shots is None else 0.1
    held = 1 / np.repeat(np.c_[0.004 + 0.03 * way, 0.003 + slip * angle], 3, axis=1)

    n, T = len(start), start if begin is None else begin
    for turn_no, gate in enumerate(GATES if shots is None else WIDE):
        if begin is not None and turn_no < GO_ON:
            continue
        # only the photos keep the right distance between such a pair
        pairs = partners(T, part, rng, back=shots is not None)
        blocks, at, g = [], [], np.zeros((n, 6))

        def add(a, b, Ja, Jb, r):                   # J: [m, rows, 6], already weighted
            for x, Jx in ((a, Ja), (b, Jb)):
                np.add.at(g, x, np.einsum('mki,mk->mi', Jx, r))
                for y, Jy in ((a, Ja), (b, Jb)):
                    blocks.append(np.einsum('mki,mkj->mij', Jx, Jy))
                    at.append(np.c_[x, y])
        r, Ji, Jj = errors(T, i, j, step)
        add(i, j, Ji * held[:, :, None], Jj * held[:, :, None], r * held)
        # near the path of the SLAM: free in the plane, but the robot doesn't fly or lean
        R = T[:, :3, :3]
        lean = np.einsum('nij,nj->ni', start[:, :3, :3], Rotation.from_matrix(
            start[:, :3, :3].transpose(0, 2, 1) @ R).as_rotvec())
        r = np.c_[T[:, :3, 3] - start[:, :3, 3], lean]
        J = np.zeros((n, 6, 6))
        J[:, :3, :3], J[:, 3:, 3:] = R, R
        w = np.tile([1.0, 1.0, *(LEVEL if shots is None else BUMPY), 0.1 if shots is None else 1.0], (n, 1))
        w[:, 0] = w[:, 1] = free
        w, k = 1 / w, np.arange(n)
        J, r = J * w[:, :, None], r * w
        np.add.at(g, k, np.einsum('mki,mk->mi', J, r))
        blocks.append(np.einsum('mki,mkj->mij', J, J))
        at.append(np.c_[k, k])
        for s in range(0, len(pairs), 256):
            a, b = pairs[s:s + 256].T
            r, Ja, Jb, ok, noise, seen = images.compare(T, a, b, gate, seed=turn_no)
            count = ok.sum(1)
            good = (count > 0.15 * seen) & (count >= 40)
            # the points of an image are wrong together, so many of them don't count as many
            w = ok * good[:, None] / noise ** 2 / (1 + (r / (gate / 3)) ** 2) ** 2
            w = w * (10 / count.clamp(min=1))[:, None]
            w, r = w.double(), r.double()
            Js = (Ja.double(), Jb.double())
            for x, Jx in zip((a, b), Js):
                np.add.at(g, x, torch.einsum('mn,mni,mn->mi', w, Jx, r).cpu().numpy())
                for y, Jy in zip((a, b), Js):
                    blocks.append(torch.einsum('mn,mni,mnj->mij', w, Jx, Jy).cpu().numpy())
                    at.append(np.c_[x, y])
        if ties:
            add(*upright_terms(T, ties, max(3.0, 30.0 / 2 ** (turn_no - GO_ON))))   # at first all have a say
        for who, H, v, _ in shots.terms(T, PIXELS[turn_no], error, use) if shots else ():
            np.add.at(g, who, v.reshape(*who.shape, 6))
            m, o = who.shape
            blocks.append(H.reshape(m, o, 6, o, 6).transpose(0, 1, 3, 2, 4).reshape(-1, 6, 6))
            at.append(np.stack(np.broadcast_arrays(who[:, :, None], who[:, None]), -1).reshape(-1, 2))
        B, P = np.concatenate(blocks), np.concatenate(at)
        row = np.broadcast_to((6 * P[:, 0, None] + np.arange(6))[:, :, None], B.shape)
        col = np.broadcast_to((6 * P[:, 1, None] + np.arange(6))[:, None], B.shape)
        H = sparse.csc_matrix((B.ravel(), (row.ravel(), col.ravel())), shape=(6 * n, 6 * n))
        x = -spsolve(H, g.ravel(), permc_spec='MMD_AT_PLUS_A').reshape(n, 6)
        x *= np.minimum(1, 0.2 / np.maximum(np.abs(x).max(1, keepdims=True), 1e-9))
        T = moved_by(T, x)
    return T


def look(rec, images: Images, T: np.ndarray, odom: np.ndarray, part: np.ndarray) -> Optional[Seen]:
    """What the photos show, or None if that is too little."""
    if len(T) > MOST_PHOTOS:
        LOG.info('Too long a way to compare its photos')
        return None
    shots = Seen(rec, images.stamps, T, odom, part, images)
    if len(shots) < 10 or shots.holds(part).mean() < 0.3:
        LOG.info('The photos have too little in common: only the depth images are compared')
        return None
    return shots


def refine(rec, nodes: List[Dict], poses: np.ndarray, parts: List[int] = None,
           error: Optional[float] = None, photos: bool = True) -> Tuple[np.ndarray, float]:
    """The poses of the nodes, moved so that all depth images fit together, and the error of the
    camera's distances (see bagdata.nearer), which is measured if it isn't given.
    photos: compare them, too. Much slower, and much better outdoors."""
    t0 = time.time()
    part = np.repeat(np.arange(len(parts)), parts) if parts else np.zeros(len(nodes), int)
    key = choose(nodes, poses, MOST_IMAGES if photos else QUICK_IMAGES)
    if len(key) < 10:
        return poses, error or 0.0
    images = Images(rec, np.array([nodes[k]['stamp'] for k in key]))
    rng = np.random.default_rng(0)
    old, own, measured = poses[key], part[key], images.z
    odom = np.array([nodes[k]['odom'] for k in key])
    test = partners(old, own, rng)
    test = test[rng.permutation(len(test))[:1500]]
    before = agree(images, old, test)

    def attempt(error, free=FREE):
        images.z = nearer(measured, error)
        turn, floors = tilt(images, old)
        if floors < 20:
            turn, floors = tilt_rough(images, old, error)
        X = np.eye(4)
        if np.degrees(np.linalg.norm(turn)) < 4:
            X[:3, :3] = Rotation.from_rotvec(turn).as_matrix()
        T = solve(images, old @ X, odom @ X, own, free)
        return T, X, longer(old, T, own), floors
    if error is None:       # with the right one the way is as long as it was: almost a straight line
        some = 0.02
        far, near = attempt(0.0)[2], attempt(some)[2]
        error = float(np.clip((far - 1) / (far - near) * some, 0, MOST_ERROR)) if far - near > 0.005 else 0.0
    # what looks alike but isn't the same (long corridors, equal rooms) can pull poses far away
    for free in (FREE, FREE / 5, FREE / 20):
        result = attempt(error, free)
        away = np.linalg.norm(result[0][:, :3, 3] - old[:, :3, 3], axis=1)
        if away.max() < TOO_FAR:
            break
    images.z = nearer(measured, error)
    T, X, _, floors = result
    LOG.info('The camera is turned by %.1f deg from its description (%d views of the floor) and measures '
             '%.1f cm too far at 1 m, %.0f cm at 2 m', np.degrees(rotation_angle(X[:3, :3])), floors,
             100 * error, 400 * error)
    after, trusted = agree(images, T, test), away.max() < TOO_FAR
    shots = look(rec, images, old, odom, own) if photos else None
    if shots:
        hidden = np.random.default_rng(1).permutation(len(shots))
        hidden, use = hidden[:len(hidden) // 10], hidden[len(hidden) // 10:]        # some only check the result
        was = shots.off(T if trusted else old @ X, error, hidden)
        # without a photo that shows the same as the one before, the path of the SLAM is all there is
        better = solve(images, old @ X, odom @ X, own, np.where(shots.holds(own), PHOTOS_SAY, FREE), shots, error, use)
        now, fits = shots.off(better, error, hidden), agree(images, better, test)
        back = opposite(old, own, rng)[:1500]
        back_was, back_now = (agree(images, x, back)[1] for x in (T if trusted else old @ X, better))
        LOG.info('The same detail in %d pairs of photos (%d of another time): %.1f pixels apart (%.0f %% more than 5) '
                 '-> %.1f (%.0f %%), %.0f s', shots.pairs, shots.again, was[0], 100 * was[1], now[0], 100 * now[1],
                 time.time() - t0)
        if now[1] < was[1] and fits[1] < max(before[1], after[1] + 0.02) and back_now < back_was + 0.02:
            T, after, trusted = better, fits, True
            standing, free = Upright(rec, images.stamps, own, error), np.where(shots.holds(own), PHOTOS_SAY, FREE)
            ties = standing.ties(T)
            for _ in range(2 if ties else 0):
                better = solve(images, old @ X, odom @ X, own, free, shots, error, use, ties, T)
                new = standing.ties(better)
                was, now = shots.off(T, error, hidden), shots.off(better, error, hidden)
                back_was, back_now = (agree(images, x, back)[1] for x in (T, better))
                fits = agree(images, better, test)
                good = upright_fit(new) > upright_fit(ties) + 0.005 and now[1] < was[1] + 0.01 \
                    and fits[1] < after[1] + 0.01 and back_now < back_was + 0.01
                LOG.info('Upright things seen again from elsewhere, %d places: %.0f %% -> %.0f %% in the same place%s',
                         len(ties), 100 * upright_fit(ties), 100 * upright_fit(new), '' if good else ', not used')
                if not good:
                    break
                T, after, ties = better, fits, new
            away = np.linalg.norm(T[:, :3, 3] - old[:, :3, 3], axis=1)
        else:
            LOG.info('The photos do not fit to the depth images: they are not used')
    LOG.info('The same surface in two depth images: %.1f cm apart (%.0f %% more than 5 cm) -> %.1f cm '
             '(%.0f %%); poses moved by %.1f cm (median), %.1f cm (max), %.0f s', 100 * before[0],
             100 * before[1], 100 * after[0], 100 * after[1], 100 * np.median(away), 100 * away.max(),
             time.time() - t0)
    if after[1] > before[1] or not trusted:
        LOG.info('That is not better: the path stays as it was')
        return poses, error
    # the images in between move like those next to them
    stamps, out = np.array([node['stamp'] for node in nodes]), poses.copy()
    for one in np.unique(part):
        mine, of = np.nonzero(part == one)[0], np.nonzero(own == one)[0]
        if not len(of):
            continue
        t = stamps[key[of]]
        b = np.clip(np.searchsorted(t, stamps[mine]), 1, max(len(of) - 1, 1))
        a, b = of[b - 1], of[np.minimum(b, len(of) - 1)]
        f = np.clip((stamps[mine] - stamps[key[a]]) / np.maximum(stamps[key[b]] - stamps[key[a]], 1e-6), 0, 1)
        # by odometry from both sides, blended
        o = np.array([nodes[m]['odom'] for m in mine]) @ X
        A, B = T[a] @ _inv(odom[a] @ X) @ o, T[b] @ _inv(odom[b] @ X) @ o
        way = Rotation.from_matrix(A[:, :3, :3].transpose(0, 2, 1) @ B[:, :3, :3]).as_rotvec()
        M = A.copy()
        M[:, :3, 3] = (1 - f)[:, None] * A[:, :3, 3] + f[:, None] * B[:, :3, 3]
        M[:, :3, :3] = A[:, :3, :3] @ Rotation.from_rotvec(f[:, None] * way).as_matrix()
        out[mine] = M
    return out, error
