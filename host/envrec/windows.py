"""Puts windows into the gap that they leave in the wall or the roof, and removes what is behind them.

The depth camera looks through glass: a window is a gap in the cloud, and behind it are dots of the
garden, of the house opposite, or reflections that are nowhere. The outlines in the photos say which gap
is a window and roughly where it is. Exactly where it ends say the dots around it: the pane is put
where the wall or its frame ends and nothing begins.

A dot is behind a window if the cameras saw it through the glass. What was also seen past it is real:
the next room behind a glass door, where the robot was, too."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .geometry import invert, Near

LOG = logging.getLogger('envrec.windows')
ON_PLANE = 0.06     # m, dots this close to the plane are the wall or the frame
SEARCH = 0.20       # m, the gap may end this far from the outline
BESIDE = 0.08       # m on both sides of an edge are compared
CONTRAST = 0.3      # so much more of the outer side must have dots
SOLID = 0.7         # so much of its rectangle the outline must fill, else it is no rectangle
BEHIND = 0.2        # m behind the wall: the frame, the glass and plants on the sill are nearer
RIM = 0.05          # m, sight lines this far beside the pane pass through it, too
PAST = 0.15         # share of the sight lines past the glass from which a dot is real
AROUND = 15         # dots that decide together
ONE_WALL = 0.2      # m, windows whose planes are this close are in one wall
PIECES = 0.15       # panes that cover each other this much are pieces of one (common area / smaller one)
FILLED = 0.7        # so much of the joined pane its pieces must fill
WIDEST = 3.5        # m, no pane is larger
IN_ROW = 0.12       # m, edges of neighbours this close are at one height
FRAME = 0.05        # m
GLASS_COLOR, FRAME_COLOR = np.array([159, 196, 220]) / 255, np.array([240, 240, 240]) / 255
ROOF = 0.85         # a wall that fits almost as well is likelier than a sloping roof
ROOF_ASKEW = 0.75
SIDES = 12          # around a window
APART = 0.3         # m between the cameras that are asked, if they look the same way
STRIP = 0.75        # m, a wall that ends this close to a window goes on up to it
THROUGH = 0.15      # m, a photo that measured something this far behind a spot looks through it
LONGEST = 6         # m, so far a wall goes on beside its window
SMALLEST = 0.3      # m, smaller panes hide nothing
HOLE = 0.25         # at most so much of a gap has dots where a single photo shows a window
DECORATED = 0.45    # or so much, with plants on the sill, if there is wall on all four sides
SOLID_SIDE = 0.5    # so much of the wall beside it must have dots, else on three
CORNER = 0.4        # m, a window that reaches further past the corner of its room was measured there


class Glass(NamedTuple):
    """A pane: plane n * x = d, and its corners along it and up."""
    n: np.ndarray
    d: float
    along: np.ndarray
    up: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def crossed(self, eye: np.ndarray, q: np.ndarray, rim: float = RIM) -> np.ndarray:
        """Does the line from the eye to each point go through the pane?"""
        a, b = eye @ self.n - self.d, q @ self.n - self.d
        t = a / np.where(np.abs(a - b) < 1e-9, 1e-9, a - b)
        at = eye + (q - eye) * t[:, None]
        at = np.c_[at @ self.along, at @ self.up]
        return (a * b < 0) & np.all((at > self.low - rim) & (at < self.high + rim), axis=1)


def directions(q: np.ndarray, n: np.ndarray, side: np.ndarray, eye: np.ndarray, yaw: float,
               askew: float) -> List[Tuple[np.ndarray, float]]:
    """Which ways a window may face, and how likely each is: like the walls, like upright surfaces around it, or
    like a sloping roof. q, n, side: the dots around it, and on which side of it they are."""
    out = [(np.array([np.cos(a), np.sin(a), 0.0]), 1.0) for a in yaw + np.arange(4) * np.pi / 2]
    upright = np.abs(n[:, 2]) < 0.3
    turn = np.degrees(np.arctan2(n[upright, 1], n[upright, 0]) - yaw) % 360
    count = np.histogram(turn, np.arange(0, 361, 10))[0]
    for k in np.argsort(-count)[:4]:
        a = np.radians(10 * k + 5)
        if count[k] > 20 and abs((a + np.pi / 4) % (np.pi / 2) - np.pi / 4) > 0.2:
            out.append((np.array([np.cos(a + yaw), np.sin(a + yaw), 0.0]), askew))
    # A roof window sits deep in its roof: what is beside it is often only the sides of the recess. But
    # its edges lie on the slope, so planes through dots on three sides of it are tried
    rng = np.random.default_rng(0)
    one, two, three = (rng.integers(0, len(q), 6000) for _ in range(3))
    apart = [np.abs((side[a] - side[b] + SIDES // 2) % SIDES - SIDES // 2) >= SIDES // 4
             for a, b in ((one, two), (two, three), (one, three))]
    ok = apart[0] & apart[1] & apart[2]
    m = np.cross(q[two[ok]] - q[one[ok]], q[three[ok]] - q[one[ok]])
    long = np.linalg.norm(m, axis=1)
    m, at = m[long > 0.05] / long[long > 0.05, None], q[one[ok]][long > 0.05]
    m *= np.where(np.einsum('ij,ij->i', m, eye - at) < 0, -1, 1)[:, None]
    m = m[(m[:, 2] < -0.55) & (m[:, 2] > -0.95)]        # steeper is no roof, but a wall and its sill
    turn = np.arctan2(m[:, 1], m[:, 0]) - yaw
    square = np.round(turn / (np.pi / 2)) * 90
    turn = np.degrees(turn)
    along = np.abs(turn - square) < 25                  # most roofs go along the walls, too
    turn = np.where(along, square, np.round(turn / 10) * 10).astype(int) % 360
    slope = np.round(np.degrees(np.arcsin(-m[:, 2])) / 5).astype(int) * 5
    for some, most, weight in ((along, 12, ROOF), (~along, 8, ROOF_ASKEW)):
        ways, count = np.unique(np.c_[turn[some], slope[some]], axis=0, return_counts=True)
        for k in np.argsort(-count)[:most]:
            if count[k] >= 10:
                a, tilt = yaw + np.radians(ways[k, 0]), np.radians(ways[k, 1])
                out.append((np.array([np.cos(a) * np.cos(tilt), np.sin(a) * np.cos(tilt), -np.sin(tilt)]), weight))
    return out


def gap(there: np.ndarray, outline: np.ndarray, cell: float) -> Optional[List[int]]:
    """The rectangle of the gap. there: cells of the plane with dots, outline: those of the window.
    Returns the first and last + 1 row and column. None if the outline is no rectangle."""
    rows, columns = np.nonzero(outline)
    box = []
    for x in (rows, columns):
        lo, hi = np.percentile(x, [2, 98])
        box += [int(lo), int(hi) + 1]
    if outline[box[0]:box[1], box[2]:box[3]].mean() < SOLID:
        return None
    reach, side = round(SEARCH / cell), round(BESIDE / cell)
    out = list(box)
    for k in range(4):
        table = there if k < 2 else there.T
        a, b = (box[2], box[3]) if k < 2 else (box[0], box[1])
        cut = (b - a) // 10                         # the corners belong to the other edges
        share = table[:, a + cut:b - cut].mean(1)
        sign = 1 if k % 2 else -1                   # where outside is
        best = CONTRAST
        limit = min(reach, (box[k // 2 * 2 + 1] - box[k // 2 * 2]) // 4)
        for x in range(box[k] - reach, box[k] + reach + 1):
            if (box[k] - x) * sign > limit:         # not deep into the window
                continue
            before, after = share[max(x - side, 0):max(x, 0)], share[max(x, 0):max(x + side, 0)]
            if not len(before) or not len(after):
                continue
            step = (after.mean() - before.mean()) * sign - 0.5 * abs(x - box[k]) / reach * CONTRAST
            if step > best:
                best, out[k] = step, x
    return out if out[1] - out[0] > 2 and out[3] - out[2] > 2 else box


def is_hole(there: np.ndarray, box: List[int], cell: float) -> bool:
    """Is this rectangle an opening with a wall around it? there: cells of the plane with dots."""
    a, b, c, d = box
    wide, inner = max(1, round(BESIDE / cell)), max(1, round(RIM / cell))
    if min(b - a, d - c) <= 2 * inner:
        return False
    filled = there[a + inner:b - inner, c + inner:d - inner].mean()
    sides = [there[max(a - wide, 0):a, c:d], there[b:b + wide, c:d],
             there[a:b, max(c - wide, 0):c], there[a:b, d:d + wide]]
    solid = sum(x.size > 0 and x.mean() > SOLID_SIDE for x in sides)
    return bool(filled < HOLE and solid >= 3 or filled < DECORATED and solid == 4)


def in_room(glass: Glass, others: List[Glass]) -> Glass:
    """A window ends at the corner of its room, if a window in the other wall says where that is. Else the corner
    moves, see make_room() in rooms.py. What would lose much isn't cut: rather is the corner somewhere else."""
    if abs(glass.n[2]) > 0.1:
        return glass
    low, high = glass.low.copy(), glass.high.copy()
    corners = []                                            # lines n * x = d, the room is where it is larger
    for g in others:
        middle = g.n * g.d + g.along * (g.low[0] + g.high[0]) / 2
        if abs(g.n[2]) < 0.1 and 0 < middle @ glass.n - glass.d < LONGEST:
            corners.append((g.n[:2], glass.n[:2] * glass.d + g.n[:2] * g.d))
    for n, at in corners:
        if abs(n @ glass.n[:2]) > 0.2:
            continue
        side, at = n @ glass.along[:2], float(at @ glass.along[:2])
        if side > 0 and 0 < at - low[0] < CORNER:
            low[0] = at
        elif side < 0 and 0 < high[0] - at < CORNER:
            high[0] = at
    kept = (high[0] - low[0]) / (glass.high[0] - glass.low[0])
    return glass._replace(low=low, high=high) if kept > 0.6 and high[0] - low[0] > SMALLEST else glass


def up_to_window(p: np.ndarray, color: np.ndarray, walls: List[Dict], panes: List[Glass], photos: List[Dict],
                 off: Callable, voxel: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The corner between a window and the wall beside it is often hidden or too dark to measure: goes on with
    the wall up to the window. walls: from fit_walls(). off: photo, points -> how much further away they are
    than measured, NaN: unknown. Not where photos look through. Returns new dots, their colours and normals."""
    new: List[Tuple] = []
    tree = cKDTree(p)
    for g in panes:
        if abs(g.n[2]) > 0.1:
            continue
        for s in (g.low[0], g.high[0]):
            edge = (g.n * g.d + g.along * s)[:2]
            best = None
            for w in walls:
                if abs(w['normal'] @ g.n[:2]) > 0.5:        # it goes on in the window's own wall
                    continue
                k = int(np.argmin(np.linalg.norm(w['ends'] - edge, axis=1)))
                end, way = w['ends'][k], w['ends'][k] - w['ends'][1 - k]
                long = np.linalg.norm(edge - end)
                if 2 * voxel < long < STRIP and (edge - end) @ way > 0.8 * long * np.linalg.norm(way) \
                        and (best is None or long < best[0]):
                    best = long, end, way / np.linalg.norm(way), w
            if best is None:
                continue
            long, end, way, w = best
            ahead = (edge - end) / long
            t, z = [x.ravel() for x in np.meshgrid(np.arange(voxel / 2, long, voxel), np.arange(*w['z'], voxel))]
            q = np.c_[end + t[:, None] * ahead, z]
            through = np.zeros(len(q), int)
            for f in photos:
                if np.linalg.norm(f['T'][:2, 3] - edge) < 6:
                    through += np.nan_to_num(off(f, q)) < -THROUGH
            if (through > 1).mean() > 0.3:
                LOG.info('The wall beside a window stays open for %.2f m: photos look through', long)
                continue
            q = q[(through < 2) & np.isinf(tree.query(q, distance_upper_bound=1.2 * voxel)[0])]
            on = np.nonzero((np.abs(p[:, :2] @ w['normal'] - w['d']) < ON_PLANE)
                            & (np.abs((p[:, :2] - end) @ way + STRIP / 2) < STRIP / 2 + 0.1))[0]
            if not len(q) or len(on) < 50:
                continue
            # its colours are those of the wall, mirrored at its end
            like = np.c_[end - ((q[:, :2] - end) @ ahead)[:, None] * way, q[:, 2]]
            normal = np.array([-ahead[1], ahead[0], 0.0])
            normal *= np.sign(normal[:2] @ w['normal'])
            new.append((q, color[on[cKDTree(p[on]).query(like)[1]]], np.tile(normal, (len(q), 1))))
            LOG.info('The wall beside a window was closed up to it: %.2f m, %d dots', long, len(q))
    if not new:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    return tuple(np.concatenate(x) for x in zip(*new))


def shared(a: Glass, b: Glass) -> np.ndarray:
    """How far two panes of one wall cover each other, along it and up. < 0: so far apart."""
    return np.minimum(a.high, b.high) - np.maximum(a.low, b.low)


def line_up(panes: List[Glass]) -> Tuple[List[Glass], List[int]]:
    """Puts the panes of one wall into one plane, joins the pieces of a window and lines up neighbours. panes: the
    surest first. Returns the panes that are left, and for each one given the number of the one it is now in."""
    walls: List[List[int]] = []
    for k, g in enumerate(panes):
        mine = next((w for w in walls if g.n @ panes[w[0]].n > 0.999 and abs(g.d - panes[w[0]].d) < ONE_WALL
                     and any(shared(g, panes[j])[0] > -4 for j in w)), None)
        if mine is None:
            walls.append([k])
        else:
            mine.append(k)
    out, now = list(panes), list(range(len(panes)))
    for wall in walls:
        first = panes[wall[0]]
        d = np.average([panes[k].d for k in wall], weights=[np.prod(panes[k].high - panes[k].low) for k in wall])
        left: List[int] = []
        for k in wall:
            left.append(k)
            out[k] = out[k]._replace(n=first.n, d=float(d), along=first.along, up=first.up)
        again = True
        while again:
            again = False
            for i, a in enumerate(left):
                for b in left[i + 1:]:
                    A, B = out[a], out[b]
                    both = shared(A, B)
                    if both.min() <= 0:
                        continue
                    sizes = [np.prod(g.high - g.low) for g in (A, B)]
                    low, high = np.minimum(A.low, B.low), np.maximum(A.high, B.high)
                    filled = (sum(sizes) - np.prod(both)) / np.prod(high - low)
                    inside = np.prod(both) / min(sizes)
                    if inside > 0.8 or inside > PIECES and filled > FILLED and (high - low).max() < WIDEST:
                        if (high - low).max() < WIDEST:
                            out[a] = A._replace(low=low, high=high)
                        now = [a if x == b else x for x in now]
                        left.remove(b)
                    else:               # two beside each other: they meet in the middle
                        j = int(np.argmin(both))
                        lower, upper = (a, b) if A.low[j] + A.high[j] < B.low[j] + B.high[j] else (b, a)
                        edge = (max(A.low[j], B.low[j]) + min(A.high[j], B.high[j])) / 2
                        for g, name in ((lower, 'high'), (upper, 'low')):
                            value = getattr(out[g], name).copy()
                            value[j] = edge
                            out[g] = out[g]._replace(**{name: value})
                    again = True
                    break
                if again:
                    break
        for name in ('low', 'high'):    # one height for the edges of neighbours
            rest = sorted(left, key=lambda k: getattr(out[k], name)[1])
            while rest:
                row = [k for k in rest if getattr(out[k], name)[1] - getattr(out[rest[0]], name)[1] < IN_ROW]
                rest = rest[len(row):]
                z = np.average([getattr(out[k], name)[1] for k in row],
                               weights=[np.prod(out[k].high - out[k].low) for k in row])
                for k in row:
                    value = getattr(out[k], name).copy()
                    value[1] = z
                    out[k] = out[k]._replace(**{name: value})
    names = {k: i for i, k in enumerate(dict.fromkeys(now))}
    return [out[k] for k in names], [names[k] for k in now]


def draw(glass: Glass, voxel: float) -> Tuple[np.ndarray, np.ndarray]:
    """The dots of a pane with its frame, and their colours."""
    s, t = [np.linspace(a + voxel / 2, b - voxel / 2, max(2, round((b - a) / voxel)))
            for a, b in zip(glass.low, glass.high)]
    at = np.stack(np.meshgrid(s, t), -1).reshape(-1, 2)
    return glass.n * glass.d + at[:, :1] * glass.along + at[:, 1:] * glass.up, colors(glass, at)


def colors(glass: Glass, at: np.ndarray) -> np.ndarray:
    """Glass in one even colour, as a photo of what is outside would be a smear on it. at: along it and up."""
    edge = np.any((at < glass.low + FRAME) | (at > glass.high - FRAME), axis=1)
    return np.where(edge[:, None], FRAME_COLOR, GLASS_COLOR)


def box_of(glass: Glass) -> Optional[Dict]:
    """Its box as in scene.json. None in a sloping roof: boxes stand upright."""
    if abs(glass.n[2]) > 0.1:
        return None
    middle, size = (glass.low + glass.high) / 2, glass.high - glass.low
    return {'center': (glass.n * glass.d + glass.along * middle[0] + glass.up * middle[1]).tolist(),
            'size': [float(size[0]), 0.06, float(size[1])],
            'yaw': float((np.arctan2(glass.along[1], glass.along[0]) + np.pi / 2) % np.pi - np.pi / 2)}


def walked_through(glass: Glass, eyes: np.ndarray) -> bool:
    """Did the robot drive through it? Then it is a door that stood open. eyes: in the order of the path."""
    side = eyes @ glass.n - glass.d
    for k in np.nonzero(side[:-1] * side[1:] < 0)[0]:
        if np.linalg.norm(eyes[k + 1] - eyes[k]) < 0.5 and glass.crossed(eyes[k], eyes[k + 1][None], 0)[0]:
            return True
    return False


def behind(p: np.ndarray, panes: List[Glass], poses: np.ndarray, K: np.ndarray, size,
           max_depth: float, visible: Callable) -> np.ndarray:
    """Which dots were seen only through a window? K, size: of the depth camera, that measured them.
    visible: pose -> sorted numbers of the dots that nothing hides from there."""
    out = np.zeros(len(p), bool)
    if not panes:
        return out
    near = Near(p)
    corner = np.maximum(K[:2, 2], np.array(size) - K[:2, 2]) / K[[0, 1], [0, 1]]
    reach = max_depth * np.sqrt(1 + corner @ corner)
    # from about the same place in about the same direction is enough once
    _, some = np.unique(np.c_[poses[:, :3, 3] / APART, poses[:, :3, 2] * 3].round().astype(int), axis=0,
                        return_index=True)
    for glass in panes:
        a, b = (glass.low + glass.high) / 2
        middle = glass.n * glass.d + glass.along * a + glass.up * b
        i = near(middle, reach + np.max(glass.high - glass.low))
        i = i[(p[i] @ glass.n - glass.d < -BEHIND) & ~out[i]]
        if not len(i):
            continue
        q = p[i]

        def look(k):
            """What this camera sees of the dots behind the glass: on lines through it, and which are free."""
            W = invert(poses[k])
            c = q @ W[:3, :3].T + W[:3, 3]
            z = np.maximum(c[:, 2], 1e-3)
            u, v = c[:, 0] / z * K[0, 0] + K[0, 2], c[:, 1] / z * K[1, 1] + K[1, 2]
            seen = np.nonzero((c[:, 2] > 0.1) & (z < max_depth + 0.3) & (u >= 0) & (v >= 0)
                              & (u < size[0]) & (v < size[1]))[0]
            if not len(seen):
                return seen, seen, seen
            cross = glass.crossed(poses[k][:3, 3], q[seen])
            # a wall may be in between, beside the glass or before it
            free = np.isin(i[seen], visible(poses[k]), assume_unique=True)
            return seen[cross], seen[cross & free], seen[~cross & free]

        lines, through, past = (np.zeros(len(i), int) for _ in range(3))
        close = [k for k in some if np.linalg.norm(poses[k][:3, 3] - middle) < 2 * reach]
        with ThreadPoolExecutor(6) as pool:
            for a, b, c in pool.map(look, close):
                lines[a] += 1
                through[b] += 1
                past[c] += 1
        # Seen at a shallow angle a surface shows only some of its dots, and a few dots shine through gaps in a
        # wall. So those around a dot decide with it
        known = np.nonzero(through + past)[0]
        real = np.zeros(len(i), bool)
        if len(known):
            away, j = cKDTree(q[known]).query(q, k=min(AROUND, len(known)), distance_upper_bound=0.5, workers=-1)
            away, j = away.reshape(len(q), -1), j.reshape(len(q), -1)
            there = np.isfinite(away)
            j = known[np.where(there, j, 0)]
            real = (past[j] * there).sum(1) > PAST * ((through + past)[j] * there).sum(1)
        out[i[(lines > 0) & ~real]] = True
    return out
