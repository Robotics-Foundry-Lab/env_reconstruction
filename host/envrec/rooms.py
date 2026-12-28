"""Closes the measured walls to rooms with right angles.

fit_walls() of scene.py gives the pieces of wall that were seen: a little slanted, with gaps, some twice.
Here they become lines along two directions, which cut the flat into cells. Cells that were scanned are
inside, and the outer walls run around them. Of several outlines that fit about equally well the one with
the fewest corners wins, so a room becomes a rectangle if it can be one. What lies behind a wall and was
neither entered nor has furniture was seen through a window or in a mirror, and is no room. Inside, a
wall is where one was seen and no furniture explains it, and reaches to the next wall square to it. Where the
camera looked through there is none: the edge of a table or a shelf lines up like a wall, but is open above."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

GRID = 0.1          # m
ON_LINE = 0.15      # m, a window this close to a wall is in it
PAST_CORNER = 0.6   # m, a window reaches at most this far past the corner of a room, else it is a mistake
SLANTED = np.radians(20)    # a wall turned more than this is not made straight, but left out
ONE_LINE = 0.35     # m, walls closer together are one, seen from both sides or twice
CORNER = 0.35       # m2, so much may be wrong for one corner less
GAP = 1.2           # m, a door or furniture before the wall: it goes on behind
SHORTEST = 0.9      # m, inner walls
ALONE = 1.5         # m, those that touch no other wall
SOLID = 0.4         # of the height of a wall that was seen, less is open: the camera looked through the rest
BESIDE = 0.6        # m, an inner wall so close along an outer one is the same
FLOOR_SEEN = 0.2    # of a room that was never entered. Less was only seen through a window or in a mirror
WIDE = 0.8          # m, narrower cells are no rooms of their own, but the place behind furniture


def cluster(found: List[Tuple[float, float]], outer: Tuple[float, float]) -> np.ndarray:
    """Places of the lines of one direction, from (place, weight). outer: how far the scan reaches."""
    lines: List[List[float]] = []
    for at, weight in sorted(found, key=lambda f: -f[1]):
        near = next((x for x in lines if abs(x[0] - at) < ONE_LINE), None)
        if near is None:
            lines.append([at, weight])
        else:
            near[0] = (near[0] * near[1] + at * weight) / (near[1] + weight)
            near[1] += weight
    out = sorted(x[0] for x in lines)
    # no wall was seen at the end of the scan: it ends where the dots end
    if not out or out[0] > outer[0] + ONE_LINE:
        out.insert(0, outer[0])
    if out[-1] < outer[1] - ONE_LINE:
        out.append(outer[1])
    return np.array(out)


def corners(inside: np.ndarray) -> int:
    """Corners of the outline of these cells."""
    m = np.pad(inside, 1).astype(int)
    four = m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]
    across = (four == 2) & (m[:-1, :-1] == m[1:, 1:])
    return int(((four == 1) | (four == 3)).sum() + 2 * across.sum())


def simplest(share: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Which cells are inside. share: how much of each was scanned."""
    gain = area * (2 * share - 1)           # of being inside
    inside = share > 0.5
    if not inside.any():
        return inside
    best = CORNER * corners(inside) - gain[inside].sum()
    nx, ny = share.shape
    while True:
        change = None
        for a in range(nx):
            for b in range(a + 1, nx + 1):
                for c in range(ny):
                    for d in range(c + 1, ny + 1):
                        for value in (True, False):
                            if (inside[a:b, c:d] == value).all():
                                continue
                            new = inside.copy()
                            new[a:b, c:d] = value
                            cost = CORNER * corners(new) - gain[new].sum()
                            if cost < best - 1e-6 and new.any():
                                best, change = cost, new
        if change is None:
            return inside
        inside = change


def runs(on: np.ndarray) -> List[Tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(edge[::2], edge[1::2]))


def in_boxes(q: np.ndarray, boxes: List[Dict], more: float) -> np.ndarray:
    """Which places [n, 2] are in a box, seen from above, if it is larger by this (m) on each side?"""
    out = np.zeros(len(q), bool)
    for b in boxes:
        c, s = np.cos(b['yaw']), np.sin(b['yaw'])
        t = (q - np.array(b['center'][:2])) @ np.array([[c, -s], [s, c]])
        out |= np.all(np.abs(t) < np.array(b['size'][:2]) / 2 + more, axis=1)
    return out


def bins(w: np.ndarray, k: int, at: float, low: float, up: float) -> np.ndarray:
    """Where on a line k (0: x = at) from low to up a wall was seen, every 10 cm."""
    mine = w[(np.abs(w[:, k] - at) < 0.2) & (w[:, 1 - k] > low) & (w[:, 1 - k] < up), 1 - k]
    count = np.zeros(max(1, int(np.ceil((up - low) / GRID))), int)
    np.add.at(count, np.minimum(((mine - low) / GRID).astype(int), len(count) - 1), 1)
    return count >= 8                   # of about 5 x 100 dots that a whole wall has


class Looks:
    """What the camera looked through: each dot was seen from somewhere, and up to it there is nothing."""

    def __init__(self, eyes: np.ndarray, dots: np.ndarray, low: float, high: float):
        """eyes, dots [n, 3]: the dots, and where the camera was when it saw them first, turned as the walls.
        low, high: the height that counts."""
        self.eyes, self.dots, self.low, self.high = eyes, dots, low, high

    def open(self, k: int, at: float, low: float, up: float) -> np.ndarray:
        """Where on a line k (0: x = at) from low to up there is no wall, every 10 cm as in bins()."""
        size = max(1, int(np.ceil((up - low) / GRID))), max(1, round((self.high - self.low) / 0.2))

        def count(along, z):
            ok = (along > low) & (along < up) & (z > self.low) & (z < self.high)
            out = np.zeros(size, int)
            np.add.at(out, (np.minimum(((along[ok] - low) / GRID).astype(int), size[0] - 1),
                            ((z[ok] - self.low) / (self.high - self.low) * size[1]).astype(int)), 1)
            return out
        a, b = self.eyes[:, k] - at, self.dots[:, k] - at
        on = np.abs(b) < 0.25              # a thick wall is seen from both sides
        there = count(self.dots[on, 1 - k], self.dots[on, 2])
        cross = (a * b < 0) & (np.abs(b) > 0.3) & (np.abs(a) > 0.05)    # not what is on the wall itself
        e, d = self.eyes[cross], self.dots[cross]
        hit = e + (a[cross] / (a[cross] - b[cross]))[:, None] * (d - e)
        through = count(hit[:, 1 - k], hit[:, 2])
        solid = (there >= 4) & (there > through)
        known = (solid | (through >= 3)).sum(1)
        return (known > 0) & (solid.sum(1) < SOLID * known)


def entered(share: np.ndarray, X: np.ndarray, Y: np.ndarray, w: np.ndarray, lived: np.ndarray) -> np.ndarray:
    """Cells that hang together with one where the robot or furniture was, without a wall between."""
    nx, ny = share.shape
    number = np.arange(nx * ny).reshape(nx, ny)
    pairs = [(number[i, j], number[i + 1, j]) for i in range(nx - 1) for j in range(ny)
             if bins(w, 0, X[i + 1], Y[j], Y[j + 1]).mean() < 0.5]
    pairs += [(number[i, j], number[i, j + 1]) for i in range(nx) for j in range(ny - 1)
              if bins(w, 1, Y[j + 1], X[i], X[i + 1]).mean() < 0.5]
    pairs = [(a, b) for a, b in pairs if share.flat[a] > 0.3 and share.flat[b] > 0.3]
    a, b = np.array(pairs or [(0, 0)]).T
    _, part = connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (nx * ny,) * 2), directed=False)
    i, j = np.searchsorted(X, lived[:, 0]) - 1, np.searchsorted(Y, lived[:, 1]) - 1
    ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
    return np.isin(part, part[number[i[ok], j[ok]]]).reshape(nx, ny)


def outside(q: np.ndarray, walls: List[Dict]) -> float:
    """How far a place is outside of the outer walls, m. 0: inside, or there are none."""
    outer = [(np.array(w['from'][:2], float), np.array(w['to'][:2], float)) for w in walls if w.get('outer')]
    crossed, near = False, np.inf
    for a, b in outer:
        if (a[1] > q[1]) != (b[1] > q[1]) and q[0] < a[0] + (q[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]):
            crossed = not crossed
        t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        near = min(near, float(np.linalg.norm(a + t * (b - a) - q)))
    return 0.0 if crossed or not outer else near


def make_room(X: np.ndarray, Y: np.ndarray, m: np.ndarray, windows: List[Dict], R: np.ndarray):
    """Moves the corner of a room to the end of a window that reaches past it: the wall there was slanted, and
    turned to a right angle it is too near. Not if that wall has a window itself, then it is where it is.
    X, Y: the lines, changed in place. m[i, j]: is the cell left of X[i] and below Y[j] inside?"""
    lines, spans = (X, Y), []
    for b in windows:
        along = np.array([np.cos(b['yaw']), np.sin(b['yaw'])]) @ R
        k = int(abs(along[0]) > abs(along[1]))              # it lies on a line of lines[k]
        at = np.array(b['center'][:2]) @ R
        i = int(np.argmin(np.abs(lines[k] - at[k])))
        if abs(lines[k][i] - at[k]) < ON_LINE:
            spans.append((k, i, at[1 - k] - b['size'][0] / 2, at[1 - k] + b['size'][0] / 2))
    fixed = {(k, i) for k, i, *_ in spans}
    for k, i, low, high in spans:
        n, M = m if k == 0 else m.T, lines[1 - k]
        outer = n[i, 1:-1] != n[i + 1, 1:-1]                # pieces of the line with the room on one side
        for a, b in runs(outer):
            if not M[a] < (low + high) / 2 < M[b]:
                continue
            for j, end, sign in ((a, low, -1), (b, high, 1)):
                over = (end - M[j]) * sign
                if not 0 < over < PAST_CORNER or (1 - k, j) in fixed:
                    continue
                new, cells = end, n.T                       # cells[j]: the cells below M[j]
                on = j + sign
                while 0 <= on < len(M) and (new - M[on]) * sign > -0.2 and not cells[on:on + 2].any():
                    on += sign                              # no wall is on that line
                if 0 <= on < len(M) and (new - M[on]) * sign > -0.2:
                    continue
                M[j] = new
                for x in range(j + sign, on, sign):
                    M[x] = new


def close_walls(walls: List[Dict], yaw: float, scanned: np.ndarray, on_wall: np.ndarray, floor_z: float,
                high: float, path: np.ndarray, furniture: List[Dict],
                windows: List[Dict] = (), hidden: List[np.ndarray] = (), floor: Optional[np.ndarray] = None,
                looks: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> List[Dict]:
    """walls: as in scene.json. scanned [n, 2]: where floor, ceiling, things or the robot were.
    on_wall [n, 2]: dots of walls and of what hangs on them. path [n, 2]: where the robot was.
    furniture: boxes of what stands on the floor. windows: boxes of those whose place was measured, a
    wall near them goes through them. hidden: points on the floor below large things of which only one end was
    seen: they are inside, up to a wall at the other end. floor [n, 2]: dots of the floor. looks: dots [n, 3] and
    from where each was seen first. The new walls have "outer": True around
    the flat, and run so that inside is on their left."""
    if not walls or len(scanned) < 100:
        return walls
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])         # q @ R: along the walls
    q, w = scanned @ R, on_wall @ R
    found: Tuple[List, List] = ([], [])     # lines x = ..., lines y = ...
    for wall in walls:
        a, b = np.array(wall['from']) @ R, np.array(wall['to']) @ R
        way = np.abs(b - a)
        k = int(way[0] > way[1])            # it runs along x: a line y = ...
        if np.arctan2(way[k], way[1 - k]) > SLANTED:
            continue
        lo, hi = sorted((a[1 - k], b[1 - k]))
        mid = (a[k] + b[k]) / 2
        mine = w[(np.abs(w[:, k] - mid) < 0.25) & (w[:, 1 - k] > lo) & (w[:, 1 - k] < hi), k]
        found[k].append((float(np.median(mine)) if len(mine) > 50 else mid, wall['area']))

    for b in windows:
        way = np.abs(np.array([np.cos(b['yaw']), np.sin(b['yaw'])]) @ R)
        k = int(way[0] > way[1])
        if np.arctan2(way[k], way[1 - k]) < SLANTED:
            found[k].append((float((np.array(b['center'][:2]) @ R)[k]), 1000 * b['size'][0] * b['size'][2]))

    for spots in hidden:
        for k in (0, 1):
            found[k].extend((float(end), 0.01) for end in ((spots @ R)[:, k].min(), (spots @ R)[:, k].max()))

    # what was scanned, without small holes
    lo = q.min(0) - 5 * GRID
    size = np.ceil((q.max(0) - lo) / GRID).astype(int) + 5
    seen = np.zeros(size, np.uint8)
    seen[tuple(((q - lo) / GRID).astype(int).T)] = 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    seen = cv2.morphologyEx(cv2.morphologyEx(seen, cv2.MORPH_CLOSE, disc), cv2.MORPH_OPEN, disc)
    if not seen.any():
        return walls
    ends = [np.flatnonzero(seen.sum(1 - k) * GRID > 0.5) for k in (0, 1)]    # not for a few stray dots
    if not len(ends[0]) or not len(ends[1]):
        return walls
    X, Y = [cluster(found[k], (lo[k] + ends[k][0] * GRID, lo[k] + (ends[k][-1] + 1) * GRID)) for k in (0, 1)]
    if len(X) < 2 or len(Y) < 2:
        return walls
    cells = [np.clip(np.round((L - lo[k]) / GRID).astype(int), 0, size[k]) for k, L in enumerate((X, Y))]
    share = np.array([[seen[a:b, c:d].mean() if b > a and d > c else 0.0
                       for c, d in zip(cells[1], cells[1][1:])] for a, b in zip(cells[0], cells[0][1:])])
    lived = np.concatenate([path, np.array([b['center'][:2] for b in furniture]).reshape(-1, 2),
                            *hidden]) @ R
    share = np.where(entered(share, X, Y, w, lived), share, 0.0)
    if floor is not None and len(floor):
        ground = np.zeros(size, np.uint8)
        at = ((floor @ R - lo) / GRID).astype(int)
        ground[tuple(at[np.all((at >= 0) & (at < size), axis=1)].T)] = 1
        ground = cv2.morphologyEx(ground, cv2.MORPH_CLOSE, disc)
        strange = np.zeros(share.shape, bool)
        for i in range(len(X) - 1):
            for j in range(len(Y) - 1):
                used = np.any((lived[:, 0] > X[i]) & (lived[:, 0] < X[i + 1])
                              & (lived[:, 1] > Y[j]) & (lived[:, 1] < Y[j + 1]))
                part = ground[cells[0][i]:cells[0][i + 1], cells[1][j]:cells[1][j + 1]]
                strange[i, j] = (not used and min(X[i + 1] - X[i], Y[j + 1] - Y[j]) > WIDE
                                 and part.mean() < FLOOR_SEEN)
        # with rooms on two or more sides it is a corner of them that furniture hides
        near = np.pad((share > 0.5) & ~strange, 1).astype(int)
        sides = near[:-2, 1:-1] + near[2:, 1:-1] + near[1:-1, :-2] + near[1:-1, 2:]
        share = np.where(strange & (sides < 2), 0.0, share)
    inside = simplest(share, np.outer(np.diff(X), np.diff(Y)))
    if not inside.any():
        return walls
    make_room(X, Y, np.pad(inside, 1), windows, R)
    m = np.pad(inside, 1).astype(int)       # m[i, j] is the cell left of X[i] and below Y[j]

    out = []

    def add(k, at, a, b, outer):
        """A wall on line k (0: x = at) from a to b."""
        ends = np.array([[at, a], [at, b]] if k == 0 else [[a, at], [b, at]]) @ R.T
        out.append({'from': np.round(ends[0], 3).tolist(), 'to': np.round(ends[1], 3).tolist(),
                    'z': [round(floor_z, 2), round(high, 2)],
                    'area': round(abs(b - a) * (high - floor_z), 2), **({'outer': True} if outer else {})})

    solid = []                              # per direction: which pieces of its lines are a wall
    for k, (L, M) in enumerate(((X, Y), (Y, X))):
        n = m if k == 0 else m.T
        step = n[1:, 1:-1] - n[:-1, 1:-1]   # [line, piece]: +1 inside begins here, -1 it ends
        solid.append(step != 0)
        for i, at in enumerate(L):
            for sign in (1, -1):
                for a, b in runs(step[i] == sign):
                    # inside on the left: up along its right side, down along its left one
                    turn = (sign == 1) == (k == 0)
                    add(k, at, *((M[b], M[a]) if turn else (M[a], M[b])), True)
    outer = [(k, i, M[a], M[b]) for k, M in enumerate((Y, X)) for i, line in enumerate(solid[k])
             for a, b in runs(line)]
    if looks:
        dots, eyes = [np.c_[x[:, :2] @ R, x[:, 2]] for x in looks]
        view = Looks(eyes, dots, floor_z + 0.1, min(high - 0.15, floor_z + 2.3))
    # the front of a cupboard is a plane, too
    w = w[~in_boxes(on_wall, [b for b in furniture if b['size'][2] > 0.5], 0.12)]
    for k, (L, M) in enumerate(((X, Y), (Y, X))):
        n = m if k == 0 else m.T
        within = (n[1:, 1:-1] & n[:-1, 1:-1]) > 0
        inner = []                          # (how much of it was seen, place, from, to)
        for i, at in enumerate(L):
            for a, b in runs(within[i]):
                low, up = M[a], M[b]
                there = bins(w, k, at, low, up)
                spots = np.full((len(there), 2), at)
                spots[:, 1 - k] = low + (np.arange(len(there)) + 0.5) * GRID
                through = in_boxes(spots @ R.T, furniture, -0.12)
                there &= ~through
                gone = view.open(k, at, low, up) if looks else np.zeros(len(there), bool)
                there &= ~gone
                parts = [[low + x * GRID, low + y * GRID] for x, y in runs(there) if y - x >= 3]
                joined: List[List[float]] = []
                for part in parts:
                    gap = slice(int((joined[-1][1] - low) / GRID), int((part[0] - low) / GRID)) if joined else None
                    if joined and part[0] - joined[-1][1] < GAP and not through[gap].any():
                        joined[-1][1] = part[1]
                    else:
                        joined.append(part)
                for x, y in joined:
                    if y - x < SHORTEST:
                        continue
                    beside = [min(y, d) - max(x, c) for n, o, c, d in outer if n == k and abs(L[o] - at) < BESIDE]
                    if max(beside, default=0) > 0.7 * (y - x):
                        continue

                    def free(a, b):         # a door may be there, but not more than there is wall
                        return gone[int((a - low) / GRID):int(np.ceil((b - low) / GRID))].sum() * GRID < 0.7 * (y - x)
                    # on to the next line square to it
                    wide, held = y - x, False
                    much = there[int((x - low) / GRID):int(np.ceil((y - low) / GRID))].sum()
                    before, after = M[M <= x + 0.3], M[M >= y - 0.3]
                    if len(before) and x - before[-1] < GAP and free(max(before[-1], low), x):
                        x, held = before[-1], True
                    if len(after) and after[0] - y < GAP and free(y, min(after[0], up)):
                        y, held = after[0], True
                    if not held and wide < ALONE:
                        continue
                    inner.append((much, at, max(x, low), min(y, up)))
        kept: List[Tuple] = []              # of two that are side by side the one that was seen better
        for wall in sorted(inner, reverse=True):
            _, at, x, y = wall
            if not any(0 < abs(at - o) < BESIDE and min(y, d) - max(x, c) > 0.7 * (y - x) for _, o, c, d in kept):
                kept.append(wall)
                add(k, at, x, y, False)
    return out
