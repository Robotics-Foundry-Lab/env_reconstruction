"""Closes the holes that mirrors, screens and windows leave in the cloud.

The depth camera can't measure glass and black screens: it sees nothing there, or the room in the
mirror. But the photos show their outline, and around it are the frame and the wall. So the pane is
the upright plane on which the outlines of all photos fall onto the same place and that runs through
what was measured at their edge."""

import logging
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import invert

LOG = logging.getLogger('envrec.panes')
PANES = {'mirror', 'tv', 'monitor', 'window'}
PHOTOS = 8          # best photos per pane
NEAR_PANE = 0.06    # m, dots this close to the plane are the pane
TRIES = 200         # planes
IN_LINE = 0.25      # rad
AGREE = 0.6         # so much of the outlines must fall onto the same place (common area / whole area)
LARGEST = 3.5       # m


class Look:
    """The outline of a thing in one photo."""

    def __init__(self, number: int, photo: Dict, mask: np.ndarray, K: np.ndarray):
        self.number, self.T, self.K, self.mask = number, photo['T'], K, mask
        self.W = invert(photo['T'])

    def pixels(self, q: np.ndarray):
        c = q @ self.W[:3, :3].T + self.W[:3, 3]
        z = np.maximum(c[:, 2], 1e-3)
        u = np.round(c[:, 0] / z * self.K[0, 0] + self.K[0, 2])
        v = np.round(c[:, 1] / z * self.K[1, 1] + self.K[1, 2])
        h, w = self.mask.shape
        ok = (c[:, 2] > 0.15) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        return np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int), ok


def looks_of(thing, photos: List[Dict], K: np.ndarray, size) -> List[Look]:
    """The largest, surest outlines, from different places."""
    w, h = size
    best = {}
    called = [f for f in thing.found if f.word in PANES] or thing.found    # the name may have come later
    for f in called:
        if f.photo not in best or f.score > best[f.photo].score:
            best[f.photo] = f
    ranked = []
    for f in best.values():
        mask = np.unpackbits(f.mask, count=w * h).reshape(h, w)
        # only the largest part, without holes: plants and lamps stand before windows
        lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not lines:
            continue
        line = max(lines, key=cv2.contourArea)
        if cv2.contourArea(line) < 400:
            continue
        mask = cv2.drawContours(np.zeros_like(mask), [line], -1, 1, -1)
        ranked.append((f.score * np.sqrt(mask.mean()), Look(f.photo, photos[f.photo], mask, K)))
    ranked.sort(key=lambda r: -r[0])
    out: List[Look] = []
    for _, look in ranked:
        if all(np.linalg.norm(look.T[:3, 3] - o.T[:3, 3]) > 0.1 for o in out):
            out.append(look)
    return out[:PHOTOS]


def rim_dots(looks: List[Look], sees: Callable) -> np.ndarray:
    """Dots that the photos show at the edge of the outline: the frame, or the wall around it."""
    out = []
    for look in looks:
        index, u, v = sees(look.number)
        wide = max(5, int(0.05 * np.sqrt(look.mask.sum())))
        kernel = np.ones((2 * wide + 1, 2 * wide + 1), np.uint8)
        rim = (cv2.dilate(look.mask, kernel) > 0) & (cv2.erode(look.mask, kernel, borderValue=1) == 0)
        out.append(index[rim[v, u]])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, int)


class Plane:
    """Upright plane with a grid: along it, and up."""

    def __init__(self, normal: np.ndarray, d: float):
        self.n, self.d = normal, d
        self.along = np.array([-normal[1], normal[0], 0.0])

    def hit(self, look: Look, step: int = 1) -> Optional[np.ndarray]:
        """Where the rays through the outline's edge meet the plane, None if they don't."""
        lines, _ = cv2.findContours(look.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        at = max(lines, key=len)[::step, 0].astype(float)
        ray = np.c_[(at - look.K[:2, 2]) / look.K[[0, 1], [0, 1]], np.ones(len(at))] @ look.T[:3, :3].T
        eye = look.T[:3, 3]
        across = ray @ self.n
        t = (self.d - eye @ self.n) / np.where(np.abs(across) < 1e-6, 1e-6, across)
        # not from the side: a pixel would be a long stretch of the plane
        steep = np.abs(across) / np.linalg.norm(ray, axis=1) > 0.2
        if not steep.all() or t.min() < 0.1 or t.max() > 8:
            return None
        q = eye + ray * t[:, None]
        return np.c_[q @ self.along, q[:, 2]]

    def votes(self, looks: List[Look], cell: float):
        """Share of the photos that see a spot of the plane and have it inside the outline: map, its
        corner. None if it can't be."""
        lines = [(look, self.hit(look)) for look in looks]
        lines = [(look, line) for look, line in lines if line is not None]
        if len(lines) < max(1, 0.6 * len(looks)):
            return None
        every = np.concatenate([line for _, line in lines])
        low, high = every.min(0) - cell, every.max(0) + cell
        if np.any(high - low > 2 * LARGEST):
            return None
        w, h = np.ceil((high - low) / cell).astype(int)
        a, b = np.meshgrid(np.arange(w), np.arange(h))
        s, z = low[0] + (a.ravel() + 0.5) * cell, low[1] + (b.ravel() + 0.5) * cell
        q = self.n * self.d + s[:, None] * self.along + z[:, None] * np.array([0, 0, 1.0])
        inside, seen = np.zeros(w * h), np.zeros(w * h)
        for look, _ in lines:
            u, v, ok = look.pixels(q)
            seen += ok
            inside += ok & (look.mask[v, u] > 0)
        return q, inside, seen, (h, w)


def find_plane(p: np.ndarray, n: np.ndarray, rim: np.ndarray, looks: List[Look], yaw: float) -> Optional[Plane]:
    """The plane through the rim on which the outlines agree best. yaw: direction of the walls, most panes
    are in line with them."""
    q = p[rim]
    upright = np.nonzero(np.abs(n[rim, 2]) < 0.4)[0]
    if len(q) < 30 or len(upright) < 10:
        return None
    rng = np.random.default_rng(0)
    eye = np.mean([look.T[:3, 3] for look in looks], axis=0)
    planes = []
    for k in range(2 * TRIES):
        if k % 2:       # through two dots of the rim, or one and its direction
            a, b = q[rng.choice(len(q), 2, replace=False)]
            way = (b - a)[:2]
            if np.linalg.norm(way) < 0.15:
                continue
            normal = np.array([-way[1], way[0], 0]) / np.linalg.norm(way)
        else:
            i = rng.choice(upright)
            a, normal = q[i], np.r_[n[rim[i], :2], 0]
            normal /= np.linalg.norm(normal)
        off = (np.arctan2(normal[1], normal[0]) - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        if abs(off) < IN_LINE:
            normal = np.array([[np.cos(off), np.sin(off), 0], [-np.sin(off), np.cos(off), 0], [0, 0, 1]]) @ normal
        normal = normal * np.sign((eye - a) @ normal or 1)
        planes.append((float((np.abs((q - a) @ normal) < 0.03).mean()), normal, float(a @ normal)))
    planes.sort(key=lambda x: -x[0])
    best, best_value = None, 0.0
    for share, normal, d in planes[:60]:
        plane = Plane(normal, d)
        got = plane.votes(looks, 0.05)
        if got is None:
            continue
        _, inside, seen, _ = got
        agree = agreement(inside, seen)
        value = agree * (0.3 + share)
        if value > best_value and share > 0.12:
            best, best_value = plane, value
            best.agree, best.share = agree, share
    if best is None or best.agree < AGREE:
        return None
    near = np.abs(q @ best.n - best.d) < 0.04
    best.d = float(np.median(q[near] @ best.n))
    return best if best.votes(looks, 0.05) else None


def agreement(inside: np.ndarray, seen: np.ndarray) -> float:
    """How well the outlines cover each other on a plane, where the photos see it."""
    any_, share = inside > 0, inside / np.maximum(seen, 1)
    return float(share[any_].mean()) if any_.any() else 0.0


def close_panes(p, color, n, things: List, photos: List[Dict], K: np.ndarray, size, voxel: float,
                yaw: float, sees: Callable, decode: Callable, believed: Callable):
    """Adds a flat, closed surface for each mirror, screen and window. sees: photo number -> its dots,
    u, v. decode: jpeg -> RGB image. Returns the new dots, their colours and directions; the things have
    them already."""
    new_p, new_color, new_n, at, names = [], [], [], len(p), []
    tree = cKDTree(p)
    for t in things:
        if t.word not in PANES or not believed(t):
            continue
        looks = looks_of(t, photos, K, size)
        if len(looks) < 2:
            continue
        plane = find_plane(p, n, rim_dots(looks, sees), looks, yaw)
        if plane is None:
            LOG.debug('%s: no plane', t.word)
            continue
        q, inside, seen, (h, w) = plane.votes(looks, voxel)
        flat = ((inside >= 0.5 * np.maximum(seen, 1)) & (inside >= 2)).reshape(h, w).astype(np.uint8)
        flat = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, part, stats, _ = cv2.connectedComponentsWithStats(flat)
        if count < 2:
            continue
        k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        if stats[k, cv2.CC_STAT_AREA] * voxel ** 2 < 0.02 or max(stats[k, 2:4]) * voxel > LARGEST:
            continue
        pane = q[(part == k).ravel()]
        rgb = paint(pane, looks, photos, decode)
        # what is there already stays
        empty = tree.query(pane, distance_upper_bound=1.2 * voxel, workers=-1)[0] == np.inf
        # what a mirror shows, or lies behind a window, is not part of it
        flat_dots = t.dots[np.abs(p[t.dots] @ plane.n - plane.d) < NEAR_PANE]
        shared = np.zeros(0, int)
        if new_p:           # the same pane, found a second time under another word
            done = np.concatenate(new_p)
            away, dot = cKDTree(done).query(pane, distance_upper_bound=1.2 * voxel, workers=-1)
            empty &= np.isinf(away)
            shared = len(p) + np.unique(dot[np.isfinite(away)])
        t.dots = np.concatenate([flat_dots, shared, np.arange(at, at + empty.sum())]).astype(np.int64)
        at += int(empty.sum())
        new_p.append(pane[empty]), new_color.append(rgb[empty])
        new_n.append(np.tile(plane.n, (int(empty.sum()), 1)))
        names.append(f'{t.word} {stats[k, 2] * voxel:.2f} x {stats[k, 3] * voxel:.2f} m')
    if not new_p:
        return [np.zeros((0, 3))] * 3
    LOG.info('Closed: %s', ', '.join(names))
    return np.concatenate(new_p), np.concatenate(new_color), np.concatenate(new_n)


def paint(q: np.ndarray, looks: List[Look], photos: List[Dict], decode: Callable) -> np.ndarray:
    """Colours from as few photos as possible: a mirror shows something else in each."""
    rgb, open_ = np.full((len(q), 3), 0.5), np.ones(len(q), bool)
    for look in looks:
        if not open_.any():
            break
        u, v, ok = look.pixels(q)
        use = open_ & ok & (look.mask[v, u] > 0)
        rgb[use] = decode(photos[look.number]['jpeg'])[v[use], u[use]] / 255.0
        open_ &= ~use
    if open_.any() and not open_.all():
        rgb[open_] = rgb[~open_][cKDTree(q[~open_]).query(q[open_])[1]]
    return rgb
