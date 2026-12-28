"""Closes the holes that mirrors, screens and windows leave in the cloud.

The depth camera can't measure glass and black screens: it sees nothing there, or the room in the
mirror. But the photos show their outline, and around it are the frame and the wall. So the pane is
the upright plane on which the outlines of all photos fall onto the same place and that runs through
what was measured at their edge."""

import copy
import logging
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import invert
from .windows import (colors, directions, draw, gap, Glass, in_room, is_hole, line_up, ON_PLANE, shared, SIDES,
                      SMALLEST, walked_through, WIDEST)

LOG = logging.getLogger('envrec.panes')
PANES = {'mirror', 'tv', 'monitor', 'window'}
FLAT_THINGS = PANES | {'door', 'curtain'}
PHOTOS = 8          # best photos per pane
WINDOW_PHOTOS = 16  # a window and the door beside it may have been taken for one
SAME_PANE = 0.5     # outlines that cover each other this much are of one pane (common area / whole area)
SMEAR = 0.3         # m, dots of a window this close to its pane are measured wrongly
NEAR_PANE = 0.06    # m, dots this close to the plane are the pane
TRIES = 200         # planes
IN_LINE = 0.25      # rad
AGREE = 0.6         # so much of the outlines must fall onto the same place (common area / whole area)
LARGEST = 3.5       # m
CLEAR = 1 / 3       # so many of the photos show the frame of a window best, they say where it is
FRAMED_BESIDE = 0.15    # it is enough on the wall of a window that was found
FRAMED = 0.3        # so much of what is seen around a window must lie on its plane
SURE_ALONE = 0.6    # score of a window that only one photo shows
ASKEW = 0.6         # a window that is not in line with the walls must fit so much better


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


def looks_of(thing, photos: List[Dict], K: np.ndarray, size, most: int = PHOTOS) -> List[Look]:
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
    return out[:most]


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
    """Plane with a grid: along it, and up. Upright, or that of a sloping roof."""

    def __init__(self, normal: np.ndarray, d: float):
        self.n, self.d = normal, d
        self.along = np.array([-normal[1], normal[0], 0.0]) / np.hypot(*normal[:2])
        self.up = np.cross(normal, self.along)

    def on(self, q: np.ndarray) -> np.ndarray:
        return np.c_[q @ self.along, q @ self.up]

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
        return self.on(q)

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
        q = self.n * self.d + s[:, None] * self.along + z[:, None] * self.up
        inside, seen = np.zeros(w * h), np.zeros(w * h)
        for look, _ in lines:
            u, v, ok = look.pixels(q)
            seen += ok
            inside += ok & (look.mask[v, u] > 0)
        return q, inside, seen, (h, w)


def split(plane: Plane, looks: List[Look]) -> List[List[Look]]:
    """Which outlines show the same pane, if they are on this plane? Those that no other one confirms are left
    out. The pane with the most photos is first."""
    spans = []
    for look in looks:
        line = plane.hit(look, 4)
        if line is not None and np.all(np.ptp(line, axis=0) < 1.5 * LARGEST):
            spans.append((look, line.min(0), line.max(0)))
    if len(spans) < 2:
        return []
    low = np.min([s[1] for s in spans], axis=0)
    size = np.ceil((np.max([s[2] for s in spans], axis=0) - low) / 0.05).astype(int) + 1
    if size.max() > 400:
        return []
    a, b = np.meshgrid(*(np.arange(k) for k in size))
    at = low + (np.c_[a.ravel(), b.ravel()] + 0.5) * 0.05
    q = plane.n * plane.d + at[:, :1] * plane.along + at[:, 1:] * plane.up
    groups = []         # looks, how many have a spot inside, how many see it
    for look, _, _ in spans:
        u, v, seen = look.pixels(q)
        inside, best, fits = seen & (look.mask[v, u] > 0), None, SAME_PANE
        for g in groups:
            both = seen & (g[2] > 0)
            other = g[1] >= 0.5 * np.maximum(g[2], 1)
            same = (inside & other & both).sum() / max((inside | other)[both].sum(), 1)
            if same > fits:
                best, fits = g, same
        if best is None:
            groups.append([[look], inside.astype(int), seen.astype(int)])
        else:
            best[0].append(look)
            best[1] += inside
            best[2] += seen
    return sorted((g[0] for g in groups if len(g[0]) > 1), key=lambda g: -len(g))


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
            if not normal.any():        # a dot that was added has no direction
                continue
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


def frame_dots(looks: List[Look], sees: Callable):
    """Dots that the photos show just outside of the outline; in which of these photos, and on which side
    of the outline: 0..SIDES-1."""
    index, number, side = [], [], []
    for k, look in enumerate(looks):
        i, u, v = sees(look.number)
        wide = max(9, int(0.12 * np.sqrt(look.mask.sum())))
        near = cv2.dilate(look.mask, np.ones((2 * wide + 1, 2 * wide + 1), np.uint8)) > 0
        near &= cv2.dilate(look.mask, np.ones((5, 5), np.uint8)) == 0
        ok = near[v, u]
        row, column = np.nonzero(look.mask)
        turn = np.arctan2(v[ok] - (row.min() + row.max()) / 2, u[ok] - (column.min() + column.max()) / 2)
        index.append(i[ok]), number.append(np.full(ok.sum(), k))
        side.append(((turn / (2 * np.pi)) % 1 * SIDES).astype(int) % SIDES)
    return np.concatenate(index), np.concatenate(number), np.concatenate(side)


def window_plane(p: np.ndarray, n: np.ndarray, looks: List[Look], sees: Callable, yaw: float,
                 known: List[Glass] = ()) -> Optional[Plane]:
    """The plane of the wall or roof that has the gap: what the photos show all around the outline lies on
    it, and nothing further back. The outlines alone don't say how far away it is, as the camera is always
    at the same height. known: windows, then only their planes are tried."""
    index, number, side = frame_dots(looks, sees)
    if len(index) < 30:
        return None
    q, eye = p[index], np.mean([look.T[:3, 3] for look in looks], axis=0)
    cell, shape = number * SIDES + side, (len(looks), SIDES)
    sides = np.maximum((np.bincount(cell, minlength=np.prod(shape)).reshape(shape) > 0).sum(1), SIDES // 2)
    clear = min(len(looks), max(2, int(np.ceil(CLEAR * len(looks)))))

    def count(which):
        return np.bincount(cell[which], minlength=np.prod(shape)).reshape(shape)
    tried = []
    ways = [(g.n, 1.0, g.d + np.array([-0.06, -0.03, 0, 0.03, 0.06])) for g in known] or [
        (normal, weight, np.arange(*np.percentile(q @ normal, [1, 99]), 0.03))
        for normal, weight in directions(q, n[index], side, eye, yaw, ASKEW)]
    for normal, weight, places in ways:
        away = q @ normal
        for d in places:
            if eye @ normal - d < 0.2:
                continue
            on, back, front = count(np.abs(away - d) < 0.04), count(away < d - 0.1), count(away > d + 0.1)
            # few dots on it say little. Before it may be furniture, but not a whole wall
            framed = (on / np.maximum(on + back + 0.1 * front, 8)).sum(1) / sides
            # in other photos things stand before the edge, or the next window begins there
            framed = float(np.sort(framed)[-clear:].mean())
            if framed > (FRAMED_BESIDE if known else FRAMED):
                # the side of a recess lies on a plane, too, but only on one side of the window
                on, back, front = on.sum(0), back.sum(0), front.sum(0)
                around = (on > 0.3 * np.maximum(on + back + 0.1 * front, 8)).sum() / max(len(np.unique(side)), 1)
                tried.append((framed * weight * (0.5 + 0.5 * around), framed, normal, d))
    tried.sort(key=lambda x: -x[0])
    best, best_value = None, 0.0
    for value, framed, normal, d in tried[:40]:
        plane = Plane(normal, d)
        groups = split(plane, looks)
        got = plane.votes(groups[0], 0.05) if groups else None
        agree = agreement(got[1], got[2]) * np.sqrt(sum(map(len, groups)) / len(looks)) if got else 0.0
        if agree > AGREE and agree * value > best_value:
            best, best_value = plane, agree * value
            best.agree, best.share = agree, framed
    if best is not None:
        on = q[np.abs(q @ best.n - best.d) < 0.04]
        best.d = float(np.median(on @ best.n))
    return best


def into_gap(plane: Plane, q: np.ndarray, outline: np.ndarray, p: np.ndarray, voxel: float, sure: bool = True):
    """The window where the wall has its gap. q: the spots of the plane, outline: which of them
    the photos call window. Not sure: None if it isn't a clear hole in the wall."""
    extra = int(np.ceil(0.3 / voxel))
    outline = np.pad(outline, extra)
    low = plane.on(q[:1])[0] - (extra + 0.5) * voxel
    h, w = outline.shape
    near = p[np.abs(p @ plane.n - plane.d) < ON_PLANE]
    a, b = np.floor((plane.on(near) - low) / voxel).astype(int).T
    ok = (a >= 0) & (b >= 0) & (a < w) & (b < h)
    there = np.zeros((h, w), np.uint8)
    there[b[ok], a[ok]] = 1
    there = cv2.morphologyEx(there, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    box = gap(there, outline, voxel)
    if box is None:                 # an arch, or half hidden: without its thin ends
        box = [int(x) for k in np.nonzero(outline) for x in np.percentile(k, [2, 98])]
    if not sure and not is_hole(there, box, voxel):
        return None
    return Glass(plane.n, plane.d, plane.along, plane.up, low + np.array([box[2], box[0]]) * voxel,
                 low + np.array([box[3], box[1]]) * voxel)


def one_pane(plane: Plane, looks: List[Look], p: np.ndarray, voxel: float, window: bool):
    """What these outlines show on the plane: a window as Glass, others as dots. None if it can't be a pane."""
    got = plane.votes(looks, voxel)
    if got is None:
        return None
    q, inside, seen, (h, w) = got
    flat = ((inside >= 0.5 * np.maximum(seen, 1)) & (inside >= 2)).reshape(h, w).astype(np.uint8)
    flat = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, part, stats, _ = cv2.connectedComponentsWithStats(flat)
    if count < 2:
        return None
    k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    if stats[k, cv2.CC_STAT_AREA] * voxel ** 2 < 0.02 or max(stats[k, 2:4]) * voxel > LARGEST:
        return None
    if window:
        return into_gap(plane, q, part == k, p, voxel)
    return q[(part == k).ravel()]


def common(a: Glass, b: Glass) -> float:
    """How much of the smaller of two panes on one plane lies in the other."""
    both = np.prod(np.maximum(np.minimum(a.high, b.high) - np.maximum(a.low, b.low), 0))
    return float(both / min(np.prod(a.high - a.low), np.prod(b.high - b.low)))


def part_of(thing, photos: List[int]):
    """One of several panes that were taken for one thing: with the finds in these photos only."""
    out = copy.copy(thing)
    out.words = dict(thing.words)
    out.found = [f for f in thing.found if f.photo in photos]
    out.photos, out.scores = sorted({f.photo for f in out.found}), [f.score for f in out.found]
    return out


def beside(p, gaps: List, photos: List[Dict], K: np.ndarray, size, voxel: float, sure: List[Glass],
           eyes: np.ndarray) -> List[Tuple[List, Glass]]:
    """More windows in the walls of those that were found: two photos that call it one are enough, or one that
    is sure, if the wall has a clear hole there. gaps: every window in a photo. Returns the finds and the pane."""
    w, h = size
    walls: List[Glass] = []
    for g in sure:
        if abs(g.n[2]) < 0.1 and not any(g.n @ o.n > 0.999 and abs(g.d - o.d) < 0.03 for o in walls):
            walls.append(g)
    out: List[Tuple[List, Glass]] = []
    for f in gaps if walls else ():
        mask = np.unpackbits(f.mask, count=w * h).reshape(h, w)
        lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        line = max(lines, key=cv2.contourArea, default=None)
        if line is None or cv2.contourArea(line) < 400:
            continue
        look = Look(f.photo, photos[f.photo], cv2.drawContours(np.zeros_like(mask), [line], -1, 1, -1), K)
        for wall in walls:
            plane = Plane(wall.n, wall.d)
            if look.T[:3, 3] @ wall.n - wall.d < 0.2:
                continue
            got = plane.votes([look], voxel)
            if got is None or not got[1].any():
                continue
            q, inside, _, shape = got
            glass = into_gap(plane, q, (inside > 0).reshape(shape), p, voxel, sure=False)
            if glass is None or min(glass.high - glass.low) < SMALLEST or max(glass.high - glass.low) > WIDEST \
                    or walked_through(glass, eyes):
                continue
            near = [shared(glass, g) for g in sure if g.n @ wall.n > 0.999 and abs(g.d - wall.d) < 0.2]
            if any(s.min() > 0.05 for s in near) or not any(s[0] > -4 for s in near):
                continue
            k = next((k for k, (_, g) in enumerate(out)
                      if g.n @ wall.n > 0.999 and shared(glass, g).min() > 0.05), None)
            if k is None:
                out.append(([f], glass))
            else:               # the picture's edge may have cut it off: the largest that is a hole
                first = max(out[k][1], glass, key=lambda g: np.prod(g.high - g.low))
                out[k] = (out[k][0] + [f], first)
    return [(seen, g) for seen, g in out
            if len({f.photo for f in seen}) > 1 or max(f.score for f in seen) > SURE_ALONE]


def new_window(p, things: List, seen: List, glass: Glass):
    """A window of its own, found by beside(). What it was taken for loses what lies in it: the curtain beside
    it, or a window that nobody could place."""
    out = copy.copy(things[0])
    out.words, out.found = {'window': float(sum(f.score for f in seen))}, seen
    out.photos, out.scores, out.glass = sorted({f.photo for f in seen}), [f.score for f in seen], None
    dots = [np.zeros(0, np.int64)]
    for t in [t for t in things if t.word in ('curtain', 'window') and t.glass is None]:
        q = p[t.dots]
        on = np.c_[q @ glass.along, q @ glass.up]
        here = np.all((on > glass.low) & (on < glass.high), axis=1) & (q @ glass.n - glass.d < NEAR_PANE)
        if not here.any():
            continue
        dots.append(t.dots[here])
        if t.word == 'window' and here.mean() > 0.5:
            things.remove(t)
            continue
        t.dots = t.dots[~here]
        t.found = [f for f in t.found if not any(f.photo == s.photo and np.array_equal(f.mask, s.mask) for s in seen)
                   ] or t.found
    out.dots = out.where = np.unique(np.concatenate(dots))
    out.inside = np.ones(len(out.where), np.float32)
    things.append(out)
    return out


def find_windows(p, n, things: List, photos: List[Dict], K: np.ndarray, size, voxel: float, yaw: float,
                 sees: Callable, believed: Callable, eyes: np.ndarray, gaps: List) -> List[Glass]:
    """The panes of all windows. Things that were pieces of one window become one, and what was taken for
    one but is two is split; each has its pane as .glass then."""
    found, unsure = [], []

    def add(t, looks, plane):
        mine = []
        for group in split(plane, looks) if plane else []:
            glass = one_pane(plane, group, p, voxel, True)
            if glass is None or min(glass.high - glass.low) < SMALLEST:
                continue
            if walked_through(glass, eyes):
                LOG.info('window of %.2f x %.2f m: the robot drove through it, it stays open',
                         *(glass.high - glass.low))
                continue
            if not any(common(glass, other) > 0.8 for _, other in mine):
                mine.append((group, glass))
        for k, (group, glass) in enumerate(mine):
            part = part_of(t, [look.number for look in group]) if len(mine) > 1 else t
            if k:
                things.append(part)
            elif part is not t:
                things[things.index(t)] = part
            found.append((len(group), part, glass))
        return bool(mine)

    for t in [t for t in things if t.word == 'window' and believed(t)]:
        looks = looks_of(t, photos, K, size, WINDOW_PHOTOS)
        if len(looks) > 1 and not add(t, looks, window_plane(p, n, looks, sees, yaw)):
            unsure.append((t, looks))
    sure = [glass for *_, glass in found]
    for t, looks in unsure:                 # the next window in the same wall?
        middle = np.median(p[t.dots], axis=0) if len(t.dots) else np.full(3, np.inf)
        near = [g for g in sure if abs(middle @ g.n - g.d) < 1
                and -1.5 < min(middle @ g.along - g.low[0], g.high[0] - middle @ g.along)]
        if near and len(looks) >= 3:
            add(t, looks, window_plane(p, n, looks, sees, yaw, near))
    sure = [glass for *_, glass in found]
    for _, t, glass in found:               # so that nothing below takes them for unplaced ones
        t.glass = glass
    for seen, glass in beside(p, gaps, photos, K, size, voxel, sure, eyes):
        LOG.info('window of %.2f x %.2f m: a hole in the wall of another window, %d photos call it one',
                 *(glass.high - glass.low), len({f.photo for f in seen}))
        found.append((len(seen), new_window(p, things, seen, glass), glass))
    found.sort(key=lambda f: -f[0])
    panes, now = line_up([glass for *_, glass in found])
    for k, glass in enumerate(panes):
        panes[k] = in_room(glass, [g for g in panes if g is not glass])
        if panes[k] is not glass and not np.allclose(panes[k].high - panes[k].low, glass.high - glass.low):
            LOG.info('window of %.2f x %.2f m: cut to %.2f m at the corner of the room',
                     *(glass.high - glass.low), panes[k].high[0] - panes[k].low[0])
    first: Dict[int, object] = {}
    for (_, t, _), k in zip(found, now):
        if k in first:
            first[k].merge(t)
            first[k].dots = np.union1d(first[k].dots, t.dots)
            things.remove(t)
        else:
            first[k], t.glass = t, panes[k]
    return panes


def close_panes(p, color, n, things: List, photos: List[Dict], K: np.ndarray, size, voxel: float,
                yaw: float, sees: Callable, decode: Callable, believed: Callable, eyes: np.ndarray,
                gaps: List):
    """Adds a flat, closed surface for each mirror, screen and window. sees: photo number -> its dots,
    u, v. decode: jpeg -> RGB image. eyes: the camera's path. gaps: see beside().
    Returns the new dots, their colours and directions, the things have them already; the panes of
    the windows; and which of the old dots float before or behind a window and are only a smear of it. Dots
    that lie on one get its colour in color."""
    new_p, new_color, new_n, at, names = [], [], [], len(p), []
    tree = cKDTree(p)

    def add(t, pane, rgb, normal, own):
        """New dots where there are none yet. own: those that it has already."""
        nonlocal at
        empty = tree.query(pane, distance_upper_bound=1.2 * voxel, workers=-1)[0] == np.inf
        same = np.zeros(0, int)
        if new_p:           # the same pane, found a second time under another word
            done = np.concatenate(new_p)
            away, dot = cKDTree(done).query(pane, distance_upper_bound=1.2 * voxel, workers=-1)
            empty &= np.isinf(away)
            same = len(p) + np.unique(dot[np.isfinite(away)])
        t.dots = np.concatenate([own, same, np.arange(at, at + empty.sum())]).astype(np.int64)
        at += int(empty.sum())
        new_p.append(pane[empty]), new_color.append(rgb[empty])
        new_n.append(np.tile(normal, (int(empty.sum()), 1)))

    windows = find_windows(p, n, things, photos, K, size, voxel, yaw, sees, believed, eyes, gaps)
    before = np.zeros(len(p), bool)         # what stands before or on a window keeps its colour
    for t in things:
        if t.word not in FLAT_THINGS and believed(t):
            before[t.dots] = True
    smear = np.zeros(len(p), bool)
    for t in [t for t in things if t.glass is not None]:
        glass = t.glass
        on = np.c_[p @ glass.along, p @ glass.up]
        away = np.abs(p @ glass.n - glass.d)
        inside = np.all((on > glass.low) & (on < glass.high), axis=1) & ~before
        own = np.nonzero(inside & (away < NEAR_PANE))[0]
        smear[t.dots[(inside & (away >= NEAR_PANE) & (away < SMEAR))[t.dots]]] = True
        color[own] = colors(glass, on[own])
        add(t, *draw(glass, voxel), glass.n, own)
        names.append('window {:.2f} x {:.2f} m'.format(*(glass.high - glass.low)))
    for t in things:
        if t.word not in PANES or t.word == 'window' or not believed(t):
            continue
        looks = looks_of(t, photos, K, size)
        plane = find_plane(p, n, rim_dots(looks, sees), looks, yaw) if len(looks) > 1 else None
        pane = one_pane(plane, looks, p, voxel, False) if plane else None
        if pane is None:
            LOG.debug('%s: no plane', t.word)
            continue
        # what a mirror shows is not part of it
        add(t, pane, paint(pane, looks, photos, decode), plane.n,
            t.dots[np.abs(p[t.dots] @ plane.n - plane.d) < NEAR_PANE])
        names.append('{} {:.2f} x {:.2f} m'.format(t.word, *np.ptp(plane.on(pane), axis=0)))
    if not new_p:
        return *[np.zeros((0, 3))] * 3, windows, smear
    LOG.info('Closed: %s', ', '.join(names))
    return np.concatenate(new_p), np.concatenate(new_color), np.concatenate(new_n), windows, smear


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
