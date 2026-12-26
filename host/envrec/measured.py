"""The depth images behind the photos: which dots a photo really shows, and what the cloud misses.

NVBLOX averages all depth images. Where they are off by a centimetre or two, thin things like table
legs are averaged away. A mask in the photo then lands on what is behind them. So each photo is
compared with the depth images of the same moment:

  - a dot only counts for a mask if it is as far away as the depth camera measured there
  - what several photos measured inside the masks of a thing, but the cloud doesn't have, is added
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import invert

SAME_MOMENT = 0.25      # s between a photo and its depth images, at most
IMAGES = 3              # depth images per photo
FAR = 3.0               # m, measured points further away are too inexact to be added
EDGE = 3                # pixels at the edge of a mask that are not trusted


def tolerance(z):
    return 0.04 + 0.02 * z


class Measured:
    """Depth images next to each photo."""

    def __init__(self, rec, nodes: List[Dict], poses: np.ndarray, photos: List[Dict]):
        self.K = np.array(rec.depth_info.k, float).reshape(3, 3)
        self.photo_K, self.size, self.decode = rec.K, rec.size, rec.decode_photo
        stamps = np.array([n['stamp'] for n in nodes])
        self.near: Dict[float, List[int]] = {}
        for f in photos:
            away = np.abs(stamps - f['stamp'])
            self.near[f['stamp']] = [int(i) for i in np.argsort(away)[:IMAGES] if away[i] < SAME_MOMENT]
        wanted = {stamps[i]: i for some in self.near.values() for i in some}
        self.images = {wanted[t]: np.round(np.minimum(d, 60) * 1000).astype(np.uint16)
                       for t, d in rec.depth_images(wanted)}
        self.poses = poses

    def depth_at(self, i: int, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Distance of the points q from the camera of depth image i, and what it measured there (0:
        nothing)."""
        W, image = invert(self.poses[i]), self.images[i]
        c = q @ W[:3, :3].T + W[:3, 3]
        z = np.maximum(c[:, 2], 1e-3)
        u = np.round(c[:, 0] / z * self.K[0, 0] + self.K[0, 2])
        v = np.round(c[:, 1] / z * self.K[1, 1] + self.K[1, 2])
        h, w = image.shape
        ok = (c[:, 2] > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        out = np.zeros(len(q))
        out[ok] = image[v[ok].astype(int), u[ok].astype(int)] / 1000
        return c[:, 2], out

    def off(self, photo: Dict, q: np.ndarray) -> np.ndarray:
        """How much further away the points are than measured, NaN: unknown."""
        for i in self.near[photo['stamp']]:
            if i in self.images:
                z, there = self.depth_at(i, q)
                return np.where(there > 0, z - there, np.nan)
        return np.full(len(q), np.nan)

    def points(self, photo: Dict, masks: List[np.ndarray]):
        """Per mask the measured points in it: place, colour, distance."""
        w, h = self.size
        W, K = invert(photo['T']), self.photo_K
        places, ats, zs = [], [], []
        for i in self.near[photo['stamp']]:
            if i not in self.images:
                continue
            z = self.images[i].astype(np.float32) / 1000
            # between a thing and what is behind it the camera measures points that don't exist
            kernel = np.ones((3, 3), np.uint8)
            jump = cv2.dilate(z, kernel) - cv2.erode(z, kernel)
            v, u = np.nonzero((z > 0.2) & (z < FAR) & (jump < 0.03 + 0.03 * z))
            z = z[v, u]
            c = np.c_[(u - self.K[0, 2]) / self.K[0, 0] * z, (v - self.K[1, 2]) / self.K[1, 1] * z, z]
            T = self.poses[i]
            q = c @ T[:3, :3].T + T[:3, 3]
            c = q @ W[:3, :3].T + W[:3, 3]
            ok = c[:, 2] > 0.1
            q, c = q[ok], c[ok]
            at = np.c_[c[:, 0] / c[:, 2] * K[0, 0] + K[0, 2], c[:, 1] / c[:, 2] * K[1, 1] + K[1, 2]]
            ok = (at >= 0).all(1) & (at[:, 0] < w) & (at[:, 1] < h)
            places.append(q[ok]), ats.append(at[ok].astype(int)), zs.append(c[ok, 2])
        if not places:
            return [(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))] * len(masks)
        q, at, z = np.concatenate(places), np.concatenate(ats), np.concatenate(zs)
        # the two cameras don't stand in the same place: leave out what the photo can't see
        cell = at // 8
        front = np.full((h // 8 + 1, w // 8 + 1), np.inf)
        np.minimum.at(front, (cell[:, 1], cell[:, 0]), z)
        ok = z < front[cell[:, 1], cell[:, 0]] + 2 * tolerance(z)
        q, at, z = q[ok], at[ok], z[ok]
        image = self.decode(photo['jpeg'])
        kernel = np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)
        out = []
        for mask in masks:
            i = cv2.erode(mask.astype(np.uint8), kernel, borderValue=1)[at[:, 1], at[:, 0]] > 0
            out.append((q[i], image[at[i, 1], at[i, 0]] / 255.0, z[i]))
        return out


def missing(things: List, p: np.ndarray, normal: np.ndarray, free: np.ndarray, photos: List[Dict],
            measured: Measured, floor_z: float, voxel: float, quick: bool = False):
    """What the masks of each thing show and the cloud doesn't have. free: dots that belong to
    nothing yet. Returns per thing (new dots, their colours, dots of the cloud that belong to it too)."""
    w, h = measured.size
    seen: List[List] = [[] for _ in things]
    by_photo: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for n, t in enumerate(things):
        masks: Dict[int, np.ndarray] = {}
        for f in t.found:
            m = np.unpackbits(f.mask, count=w * h).reshape(h, w).astype(bool)
            masks[f.photo] = masks[f.photo] | m if f.photo in masks else m
        for k, m in masks.items():
            by_photo.setdefault(k, []).append((n, np.packbits(m)))
    boxes = [(p[t.dots].min(0), p[t.dots].max(0)) for t in things]
    for k, wanted in by_photo.items():
        masks = [np.unpackbits(m, count=w * h).reshape(h, w) for _, m in wanted]
        for (n, _), (q, rgb, z) in zip(wanted, measured.points(photos[k], masks)):
            low, high = boxes[n]
            ok = np.all((q[:, :2] > low[:2] - 0.1) & (q[:, :2] < high[:2] + 0.1), axis=1)
            ok &= (q[:, 2] > floor_z + 0.04) & (q[:, 2] < high[2] + 0.1)
            if ok.sum() >= 5:
                seen[n].append((k, q[ok], rgb[ok], z[ok]))
    tree, out = cKDTree(p), []
    for t, some in zip(things, seen):
        nothing = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
        if len(some) < (1 if quick else 2):
            out.append(nothing)
            continue
        place = np.concatenate([np.floor(q / voxel).astype(np.int64) for _, q, _, _ in some])
        color = np.concatenate([rgb for _, _, rgb, _ in some])
        cells, back, count = np.unique(place, axis=0, return_inverse=True, return_counts=True)
        color = np.stack([np.bincount(back.ravel(), color[:, c]) for c in range(3)], 1) / count[:, None]
        z = np.bincount(back.ravel(), np.concatenate([z for *_, z in some])) / count
        middle = (cells + 0.5) * voxel
        # photos that measured something here or in the next voxel, and those that look through it
        hits, through = np.zeros(len(cells), int), np.zeros(len(cells), int)
        weight = np.zeros(len(cells))
        for k, q, _, _ in some:
            near = cKDTree(q).query_ball_point(middle, 1.2 * voxel, return_length=True, workers=-1)
            hits += near > 0
            weight += np.minimum(near, 8)
            off = measured.off(photos[k], middle)
            through += (off < -0.1) & (near == 0)
        ok = (hits >= (1 if quick else 2)) & (hits >= 0.3 * (hits + through))
        cells, middle, color, weight, z = cells[ok], middle[ok], color[ok], weight[ok], z[ok]
        if not len(cells):
            out.append(nothing)
            continue
        # photos off by a few cm draw a leg several times: keep where most agree
        around = cKDTree(middle)
        pairs = around.query_pairs(3.2 * voxel, output_type='ndarray')
        most = weight.copy()
        np.maximum.at(most, pairs[:, 0], weight[pairs[:, 1]])
        np.maximum.at(most, pairs[:, 1], weight[pairs[:, 0]])
        ok = weight >= 0.5 * most
        middle, color, z = middle[ok], color[ok], z[ok]
        # only what hangs together with the thing
        whole = np.concatenate([p[t.dots], middle])
        pairs = cKDTree(whole).query_pairs(3.5 * voxel, output_type='ndarray')
        graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(whole),) * 2)
        _, piece = connected_components(graph, directed=False)
        own = np.bincount(piece[:len(t.dots)], minlength=piece.max() + 1)
        ok = (own >= 0.05 * len(t.dots))[piece[len(t.dots):]]
        middle, color, z = middle[ok], color[ok], z[ok]
        if not len(middle):
            out.append(nothing)
            continue
        away, dot = tree.query(middle, workers=-1)
        # In front of or behind a surface of the cloud, by no more than the camera is off at this
        # distance: that is the same surface. Next to its edge something is missing
        across = np.einsum('ni,ni->n', middle - p[dot], normal[dot])
        beside = np.sqrt(np.maximum(away ** 2 - across ** 2, 0))
        same = (away < 1.3 * voxel) | (beside < 1.5 * voxel) & (np.abs(across) < 0.03 + 0.015 * z ** 2)
        have, new = np.unique(dot[same]), ~same
        out.append((middle[new], color[new], have[free[have]]))
    return out


def smooth(p: np.ndarray, segment: np.ndarray, voxel: float, first: int = 1) -> np.ndarray:
    """Moves each dot onto the plane through the dots around it that belong to the same thing, so
    surfaces get smooth and the edges between things stay. At most by one voxel."""
    out, use = p.copy(), np.nonzero(segment >= first)[0]
    if len(use) < 20:
        return out
    q, own = p[use], segment[use]
    tree = cKDTree(q)
    for a in range(0, len(q), 300000):
        here = slice(a, a + 300000)
        away, j = tree.query(q[here], k=24, distance_upper_bound=3.5 * voxel, workers=-1)
        ok = np.isfinite(away)
        j[~ok] = 0
        ok &= own[j] == own[here][:, None]
        n = ok.sum(1)
        w = ok / np.maximum(n, 1)[:, None]
        c = np.einsum('nk,nki->ni', w, q[j])
        d = q[j] - c[:, None]
        value, vec = np.linalg.eigh(np.einsum('nk,nki,nkj->nij', w, d, d))
        normal = vec[:, :, 0]
        move = -np.einsum('ni,ni->n', q[here] - c, normal)
        flat = (n >= 8) & (value[:, 0] < 0.15 * value[:, 1])
        out[use[here]] += (np.clip(move, -voxel, voxel) * flat)[:, None] * normal
    return out


def tidy(p: np.ndarray, color: np.ndarray, n: np.ndarray, owner: np.ndarray, fixed: np.ndarray,
         voxel: float) -> np.ndarray:
    """Whose dot is it: where most dots around it that look alike belong to one thing, it does too.
    owner: number of the thing, -1: none. fixed: dots of floor, walls and ceiling."""
    near = np.zeros(len(p), bool)
    tree = cKDTree(p)
    mine = np.nonzero(owner >= 0)[0]
    if not len(mine):
        return owner
    away, _ = cKDTree(p[mine]).query(p, distance_upper_bound=2.5 * voxel, workers=-1)
    near = np.nonzero(np.isfinite(away) & ~fixed)[0]
    away, j = tree.query(p[near], k=20, distance_upper_bound=3 * voxel, workers=-1)
    ok = np.isfinite(away)
    j[~ok] = 0
    alike = np.exp(-((color[j] - color[near][:, None]) ** 2).sum(2) / (2 * 0.12 ** 2))
    alike *= 0.2 + np.abs(np.einsum('nki,ni->nk', n[j], n[near]))
    weight = np.where(ok & ~fixed[j], alike, 0)
    for _ in range(3):
        theirs = owner[j]
        votes = np.einsum('nk,nkl->nl', weight, (theirs[:, :, None] == theirs[:, None, :]).astype(np.float32))
        best = votes.argmax(1)
        row = np.arange(len(near))
        sure = votes[row, best] > 0.65 * np.maximum(weight.sum(1), 1e-9)
        owner = owner.copy()
        owner[near[sure]] = theirs[row, best][sure]
    return owner
