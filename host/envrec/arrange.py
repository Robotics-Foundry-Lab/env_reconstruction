"""Makes the boxes of the objects fit together: each is found on its own, but a home has rules.

  0. the walls are closed to rooms with right angles, see rooms.py
     and what is only a reflection in a mirror, screen or window goes
  1. what was found twice, or is a part of something, becomes one: a door on a cabinet is the cabinet's,
     boards above each other are one shelf
     and a curtain gives back the window it swallowed
  2. what can't be is dropped: a window of 10 cm, a chair outside of the walls
  3. pictures, windows, mirrors, doors ... lie flat on their wall, or on the cupboard they hang on;
     a window in a sloping roof stays as it was measured
  4. furniture gets the sides that the camera never saw, see boxer.py, but not through a wall;
     it stands along its wall and not in it
  5. what still sticks into each other a little is cut where they meet

Small things may be in or on others (a basket in a shelf), a chair may stand under a table. Works on
scene.json and points.bin only, so it can be used on a finished analysis, too: envrec arrange."""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .rooms import close_walls, outside

LOG = logging.getLogger('envrec.arrange')

# On a wall: the thickest they can be, m
FLAT = {'picture': 0.05, 'poster': 0.03, 'calendar': 0.05, 'painting': 0.05, 'whiteboard': 0.06, 'mirror': 0.06,
        'window': 0.12, 'door': 0.10, 'doorway': 0.15, 'wreath': 0.12, 'curtain': 0.25, 'radiator': 0.20,
        'tv': 0.12, 'monitor': 0.12}
LOOSE = {'curtain', 'radiator', 'tv', 'monitor'}      # in front of the wall: turned like it, but not moved to it
STORAGE = {'cabinet', 'wardrobe', 'shelf', 'bookshelf', 'refrigerator', 'chest of drawers', 'nightstand',
           'sideboard', 'oven', 'dishwasher', 'washing machine'}
ALONG_WALL = STORAGE | {'desk', 'bed', 'sofa'}
PARTS = {'door', 'drawer'}            # of storage
# Found twice, the second time maybe with another word
SAME = [{'chair', 'office chair', 'armchair', 'stool'}, {'table', 'desk'}, {'sofa', 'bed'},
        {'cabinet', 'wardrobe', 'shelf', 'bookshelf', 'chest of drawers', 'refrigerator', 'sideboard'},
        {'window', 'mirror'}, {'door', 'doorway'}, {'tv', 'monitor', 'laptop'},
        {'picture', 'poster', 'painting', 'calendar'},
        {'storage box', 'cardboard box', 'box', 'basket', 'crate'},
        {'clothes', 'jacket', 'shirt', 'shorts', 'towel', 'apron'}, {'pillow', 'sofa cushion', 'cushion'}]
# At least so large, m: longer side, height. Smaller ones are something else
SMALLEST = {'window': (0.3, 0.3), 'door': (0.3, 1.0), 'doorway': (0.4, 1.0), 'radiator': (0.3, 0.2),
            'person': (0.2, 0.7), 'sofa': (0.8, 0.15), 'bed': (0.8, 0.2), 'pet bed': (0.3, 0.05), 'table': (0.3, 0.2),
            'wardrobe': (0.4, 0.8), 'curtain': (0.2, 0.5), 'refrigerator': (0.35, 0.5)}
ON_FRONT = {'picture', 'poster', 'calendar', 'painting', 'mirror', 'wreath'}      # may hang on a cupboard
CLOSED = STORAGE - {'shelf', 'bookshelf'}
BOARD = 0.15        # m, a shelf that is thinner is one board of it
# How far behind the glass a dot is a reflection, m. A screen or mirror shows nothing real, not even on its
# surface; plants on the window sill can be a little behind the measured plane
GLASS = {'tv': -0.04, 'monitor': -0.04, 'mirror': -0.04, 'window': 0.15}
CLOSED_PANE = 0.6   # so much of a pane must have dots: else it is an opening, and what is behind it is real
TWICE = 0.35        # the same thing if so much of the smaller box is in the other
OUTDOORS = 0.45     # m, further outside of the walls: seen through a window or in a mirror
MUCH = 0.5          # m, what Boxer makes so much larger shows that the room goes on there
TO_WALL = 0.40      # m, what belongs on a wall is moved at most so far
LOOKS = 3_000_000   # dots are enough to know where the camera looked through
BEHIND = 0.30       # m, furniture this close to its wall stands at it


def upright_box(q: np.ndarray, yaw: float, floor_z: float) -> Dict:
    """Upright box around the dots without the few outermost ones; along the walls if that fits."""
    def around(angle):
        c, s = np.cos(angle), np.sin(angle)
        t = q[:, :2] @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(t, [1, 99], axis=0)
        return lo, hi, float(np.prod(hi - lo))

    angle = yaw
    hull = cv2.convexHull(q[:, :2].astype(np.float32))
    tight = np.radians(cv2.minAreaRect(hull)[2])
    tight = (tight + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if around(tight)[2] < 0.85 * around(yaw)[2]:
        angle = tight
    lo, hi, _ = around(angle)
    zlo, zhi = np.percentile(q[:, 2], [1, 99])
    if zlo - floor_z < 0.12:
        zlo = floor_z                           # stands on the floor
    c, s = np.cos(angle), np.sin(angle)
    mid = np.array([[c, -s], [s, c]]) @ ((lo + hi) / 2)
    return {'center': [*mid, (zlo + zhi) / 2], 'size': [*np.maximum(hi - lo, 0.02), zhi - zlo],
            'yaw': angle}


KINDS = set(FLAT) | STORAGE | ALONG_WALL | PARTS | set(SMALLEST) | set().union(*SAME)


def kind(label: str) -> str:
    """The word that the rules know: a glass cabinet is a cabinet."""
    words = label.split()
    return next((k for k in (' '.join(words[i:]) for i in range(len(words))) if k in KINDS), label)


class Box:
    """An object of scene.json with its dots."""

    def __init__(self, o: Dict, dots: np.ndarray):
        self.o, self.dots, self.label = o, dots, kind(o['label'])
        self.set(o)
        self.wall: Optional[Dict] = None
        self.ghost = False

    def set(self, box: Dict):
        self.center, self.size = np.array(box['center'], float), np.array(box['size'], float)
        self.yaw = float(box['yaw'])

    @property
    def sure(self) -> float:
        return self.o['score'] * self.o['photos']

    @property
    def volume(self) -> float:
        return float(np.prod(np.maximum(self.size, 0.02)))

    @property
    def axes(self) -> np.ndarray:
        """Rows: the directions of width and depth."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, s], [-s, c]])

    @property
    def z(self) -> Tuple[float, float]:
        return self.center[2] - self.size[2] / 2, self.center[2] + self.size[2] / 2

    def reach(self, way: np.ndarray) -> float:
        """Half its extent in this direction."""
        return float(np.abs(self.axes @ way) @ self.size[:2] / 2)

    def turn(self, yaw: float):
        """To this direction or square to it, whichever is near. The sides keep their lengths."""
        quarter = np.pi / 2
        self.yaw = yaw + quarter * round((self.yaw - yaw) / quarter)


def common(a: Box, b: Box, more: float = 0.0) -> float:
    """Share of the smaller box that is in the other. more: m, both are this much larger to the sides."""
    high = min(a.z[1], b.z[1]) - max(a.z[0], b.z[0])
    if high <= 0:
        return 0.0
    # flat things have hardly any volume: on the wall what counts is their front
    least = 0.2 if a.label in FLAT and b.label in FLAT else 0.05
    rects = [(tuple(map(float, x.center[:2])), tuple(map(float, np.maximum(x.size[:2], least) + more)),
              float(np.degrees(x.yaw))) for x in (a, b)]
    _, corners = cv2.rotatedRectangleIntersection(*rects)
    if corners is None or len(corners) < 3:
        return 0.0
    area = cv2.contourArea(cv2.convexHull(corners))
    small = min(r[1][0] * r[1][1] * max(x.size[2], 0.02) for r, x in zip(rects, (a, b)))
    return float(area * high / small)


def boards(a: Box, b: Box) -> bool:
    """Two boards of one shelf, or a board on its top."""
    if 'shelf' not in (a.label, b.label) or not {a.label, b.label} <= STORAGE:
        return False
    thin = [x.label == 'shelf' and x.size[2] < BOARD for x in (a, b)]
    gap = max(a.z[0], b.z[0]) - min(a.z[1], b.z[1])
    if not any(thin) or gap > (0.35 if all(thin) else 0.05):
        return False
    flat = [Box({**x.o, 'center': [*x.center[:2], 0], 'size': [*x.size[:2], 1], 'yaw': x.yaw}, x.dots) for x in (a, b)]
    return common(*flat) > 0.5


def same_kind(a: str, b: str) -> bool:
    return a == b or any(a in s and b in s for s in SAME)


def mirrored(b: Box, pane: Box, p: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Which dots of b do its photos see in this pane, on or behind the glass?"""
    thin = int(pane.size[1] <= pane.size[0])
    wide, high = pane.size[1 - thin] / 2, pane.size[2] / 2

    def local(q):                       # along the pane, across it, up
        xy = (q[:, :2] - pane.center[:2]) @ pane.axes[[1 - thin, thin]].T
        return np.c_[xy, q[:, 2] - pane.center[2]]
    dots = local(p[b.dots])
    looks = [v['photo'] for v in b.o.get('views', ()) if v['photo'] < len(path)]
    votes = np.zeros(len(dots))
    for eye in local(path[looks]) if looks else ():
        side = np.sign(eye[1]) or 1.0
        behind = -dots[:, 1] * side
        ray = dots - eye
        # where the line of sight, made longer if the dot is just before the glass, meets it
        t = -eye[1] / np.where(np.abs(ray[:, 1]) < 1e-6, -1e-6 * side, ray[:, 1])
        at = eye + ray * t[:, None]
        votes += (behind > GLASS[pane.label]) & (t > 0) & (np.abs(at[:, 0]) < wide) & (np.abs(at[:, 2]) < high)
    return votes > len(looks) / 2


def closed(pane: Box, p: np.ndarray, use: np.ndarray) -> bool:
    """Is it flat, and are there dots all over it? use: dots that may be of it."""
    thin = int(pane.size[1] <= pane.size[0])
    if pane.size[thin] > 0.25:
        return False
    if pane.label in ('tv', 'monitor'):         # never an opening
        return True
    near = use[np.linalg.norm(p[use, :2] - pane.center[:2], axis=1) < pane.size[1 - thin] / 2 + 0.1]
    xy = (p[near, :2] - pane.center[:2]) @ pane.axes[[1 - thin, thin]].T
    half = np.array([pane.size[1 - thin], pane.size[2]]) / 2
    at = np.c_[xy[:, 0], p[near, 2] - pane.center[2]]
    on = (np.abs(xy[:, 1]) < 0.06) & np.all(np.abs(at) < half, axis=1)
    cells = np.ceil(2 * half / 0.05).astype(int)
    there = np.unique(((at[on] + half) / 0.05).astype(int), axis=0)
    return len(there) > CLOSED_PANE * np.prod(cells)


def drop_reflections(boxes: List[Box], p: np.ndarray, path: np.ndarray, yaw: float, floor_z: float,
                     log: List[str]) -> List[Box]:
    panes = [b for b in boxes if b.label in GLASS and possible(b) and closed(b, p, np.arange(len(p)))]
    out = []
    for b in boxes:
        front = max(b.size[:2]) * b.size[2]
        for pane in panes:
            if not len(b.dots) or b is pane or same_kind(b.label, pane.label) \
                    or b.label in ('curtain', 'radiator', 'door', 'doorway') \
                    or b.label in GLASS and front > 0.5 * max(pane.size[:2]) * pane.size[2]:
                continue
            no = mirrored(b, pane, p, path)
            if no.mean() > 0.7 or (~no).sum() < 25:
                log.append(f'{b.o["name"]} is a reflection in {pane.o["name"]}')
                break
            if no.mean() > 0.03:                # partly: only what is before the glass is real
                log.append(f'{b.o["name"]} is smaller without its reflection in {pane.o["name"]}')
                b.dots = b.dots[~no]
                box = upright_box(p[b.dots], yaw, floor_z)
                if np.prod(box['size']) < b.volume:
                    b.set(box)
        else:
            out.append(b)
    return out


def split_curtains(boxes: List[Box], p: np.ndarray, color: np.ndarray, yaw: float, floor_z: float,
                   log: List[str]) -> List[Box]:
    """A dark window beside a curtain is easily taken for a part of it. The curtain is what hangs all the
    way down, and what has its colour beside that. The rest is a window if a photo shows a pane."""
    out = list(boxes)
    free = max((b.o['segment'] for b in boxes), default=9) + 1
    for b in boxes:
        long = int(b.size[1] > b.size[0])
        if b.label != 'curtain' or len(b.dots) < 200 or b.size[long] < 0.5:
            continue
        q, rgb = p[b.dots], color[b.dots].astype(float)
        u = (q[:, :2] - b.center[:2]) @ b.axes[long]
        column = ((u - u.min()) / 0.1).astype(int)
        n = column.max() + 1
        rows = np.unique(np.c_[column, (q[:, 2] / 0.1).astype(int)], axis=0)[:, 0]
        full = np.bincount(rows, minlength=n)
        core = full >= 0.7 * full.max()
        tone = np.median(rgb[core[column]], axis=0)
        near = np.array([np.linalg.norm(np.median(rgb[column == k], axis=0) - tone) < 45
                         if (column == k).any() else False for k in range(n)])
        mine = core | near
        lo = hi = int(np.argmax(full))          # only what hangs together
        while lo > 0 and mine[lo - 1]:
            lo -= 1
        while hi < n - 1 and mine[hi + 1]:
            hi += 1
        keep = (column >= lo) & (column <= hi)
        if keep.mean() > 0.97:
            continue
        whole, wide = b.dots, b.size[long]
        rest = upright_box(p[whole[keep]], yaw, floor_z)
        if max(rest['size'][:2]) > 0.95 * wide:
            continue
        b.dots = whole[keep]
        b.set(rest)
        log.append(f'{b.o["name"]} is {max(b.size[:2]):.2f} m wide, not {wide:.2f}')
        views = [v for v in b.o.get('views', ()) if v['label'] in GLASS]
        for side in (column < lo, column > hi):
            if not views or side.sum() < 100:
                continue
            box = upright_box(p[whole[side]], yaw, floor_z)
            if max(box['size'][:2]) < 0.5 or box['size'][2] < 0.4:
                continue
            b.o = {**b.o, 'views': [v for v in b.o['views'] if v not in views] or b.o['views']}
            pane = Box({**b.o, **box, 'segment': free, 'name': 'Window', 'label': 'window', 'views': views,
                        'photos': len(views), 'score': float(np.mean([v['score'] for v in views]))}, whole[side])
            log.append(f'The window beside {b.o["name"]} is an object of its own')
            out.append(pane)
            free += 1
            break
    return out


def join(boxes: List[Box], p: np.ndarray, yaw: float, floor_z: float, log: List[str]) -> List[Box]:
    """1. One box for what was found twice and for the parts of storage."""
    boxes = sorted(boxes, key=lambda b: -b.volume)
    again = True
    while again:
        again = False
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                part = a.label in STORAGE and b.label in PARTS and common(a, b, 0.12) > 0.4
                share = common(a, b)
                if a.label in FLAT and b.label in FLAT and abs(np.sin(a.yaw - b.yaw)) > 0.35 \
                        and abs(np.cos(a.yaw - b.yaw)) > 0.35:
                    continue                            # a door that stands open, and its frame
                if not part and not (same_kind(a.label, b.label) and share > TWICE) and not boards(a, b):
                    continue
                log.append(f'{b.o["name"]} is {"a part of" if part else "the same as"} {a.o["name"]}')
                best = a if part or a.sure >= b.sure else b
                known = [x for x in (a, b) if x.o.get('glass')]
                if len(known) == 1 and not part:        # the other one is only about there
                    best = known[0]
                    a.set({'center': best.center, 'size': best.size, 'yaw': best.yaw})
                dots = np.concatenate([a.dots, b.dots])
                both = upright_box(p[dots], yaw, floor_z) if len(dots) else None
                if len(known) == 1 and not part:
                    pass
                elif a.label not in FLAT and both and not part and share < 0.8 \
                        and np.prod(both['size']) < 1.3 * (a.volume + (1 - share) * b.volume):
                    a.set(both)                 # two pieces that make up a whole
                elif a.label in FLAT and share < 0.8:
                    widen(a, b)
                elif part:
                    widen(a, b)
                a.dots = dots
                a.o = {**best.o, 'photos': max(a.o['photos'], b.o['photos']), 'segment': a.o['segment'],
                       'seen': min(a.o.get('seen', 0), b.o.get('seen', 0))}
                a.label = best.label
                boxes.remove(b)
                again = True
                break
            if again:
                break
    return boxes


def widen(a: Box, b: Box):
    """a becomes so wide and high that b is in it. The thin side stays."""
    long = int(a.size[1] > a.size[0])
    way = a.axes[long]
    mid, other = a.center[:2] @ way, b.center[:2] @ way
    lo = min(mid - a.size[long] / 2, other - b.reach(way))
    hi = max(mid + a.size[long] / 2, other + b.reach(way))
    a.center[:2] += way * ((lo + hi) / 2 - mid)
    a.size[long] = hi - lo
    low, high = min(a.z[0], b.z[0]), max(a.z[1], b.z[1])
    a.center[2], a.size[2] = (low + high) / 2, high - low


def possible(b: Box) -> bool:
    """2. Is it large enough for what it is called?"""
    wide, high = SMALLEST.get(b.label, (0, 0))
    return max(b.size[:2]) >= wide and b.size[2] >= high


def in_roof(b: Box, p: np.ndarray) -> bool:
    """Is this window in a sloping roof? The surface around it says so: more of it lies on one sloping
    plane than on any upright one."""
    c, s = np.cos(b.yaw), np.sin(b.yaw)
    d = p - b.center
    near = np.all(np.abs(np.c_[d[:, :2] @ np.array([[c, -s], [s, c]]), d[:, 2]]) < b.size / 2 + 0.35, axis=1)
    near[b.dots] = False
    q = p[near]
    if len(q) < 100:
        return False
    rng = np.random.default_rng(0)
    one, two, three = (q[rng.integers(0, len(q), 1500)] for _ in range(3))
    normal = np.cross(two - one, three - one)
    long = np.linalg.norm(normal, axis=1)
    ok = long > 0.02
    normal, one = normal[ok] / long[ok, None], one[ok]
    some = q[rng.choice(len(q), min(len(q), 3000), replace=False)]
    on = (np.abs(some @ normal.T - np.einsum('ij,ij->i', one, normal)) < 0.03).mean(0)
    level = np.abs(normal[:, 2])
    return on[(level > 0.35) & (level < 0.94)].max(initial=0) > on[level < 0.2].max(initial=0)


def lines(walls: List[Dict]) -> List[Dict]:
    out = []
    for w in walls:
        a, b = np.array(w['from'], float), np.array(w['to'], float)
        long = np.linalg.norm(b - a)
        along = (b - a) / long
        out.append({'a': a, 'long': long, 'along': along, 'normal': np.array([-along[1], along[0]]),
                    'yaw': float(np.arctan2(along[1], along[0])), 'outer': w.get('outer', False), 'z': w['z'], 'area': w['area']})
    return out


def wall_of(b: Box, walls: List[Dict], far: float) -> Optional[Tuple[Dict, float]]:
    """The wall that this belongs to, and how far before it (or behind, < 0) the middle is."""
    best = None
    for w in walls:
        off = (b.center[:2] - w['a']) @ w['normal']
        t = (b.center[:2] - w['a']) @ w['along']
        half = b.reach(w['along'])
        on = min(t + half, w['long'] + 0.3) - max(t - half, -0.3)
        gap = abs(off) if b.label in FLAT else abs(off) - b.reach(w['normal'])
        if on < half or gap > far:                      # half of it must be along the wall
            continue
        # its long side should be along the wall; a small box that is no longer than deep doesn't say
        wide, deep = 2 * half, 2 * b.reach(w['normal'])
        cost = max(gap, 0) + 0.3 * max(0.0, (deep - wide) / (deep + wide))
        if max(b.size[:2]) > 0.7:                       # large and thin: its direction is known
            cost += 0.5 * abs(np.sin(b.yaw + np.pi / 2 * (b.size[1] > b.size[0]) - w['yaw']))
        if best is None or cost < best[0]:
            best = cost, w, off
    return best and best[1:]


def hang(b: Box, walls: List[Dict], eyes: np.ndarray, p: np.ndarray):
    """3. Flat on the wall, on the side that the robot saw."""
    thick = FLAT[b.label]
    found = wall_of(b, walls, TO_WALL)
    # an open door stands away from its wall, and is as it was measured. A passage may be square to it
    if found and b.label in ('door', 'doorway') and b.reach(found[0]['normal']) > 0.8 * b.reach(found[0]['along']):
        found = None
    # a pane that was seen across this wall is not on it
    if found and b.label in ('window', 'mirror') and max(b.size[:2]) > 3 * min(b.size[:2]) \
            and b.reach(found[0]['normal']) > 2 * b.reach(found[0]['along']):
        found = None
    if not found:
        thin = int(b.size[1] <= b.size[0])
        b.ghost = b.size[thin] > 0.6
        b.size[thin] = min(b.size[thin], thick)
        return
    w, off = found
    wide, deep = 2 * b.reach(w['along']), float(min(b.size[:2]))
    if len(b.dots) and abs(np.sin(2 * (b.yaw - w['yaw']))) > 0.1:   # measured anew in the wall's direction
        lo, hi = np.percentile(p[b.dots, :2] @ w['along'], [2, 98])
        b.center[:2] += w['along'] * ((lo + hi) / 2 - b.center[:2] @ w['along'])
        wide = hi - lo
    b.yaw = (w['yaw'] + np.pi / 2) % np.pi - np.pi / 2
    deep = min(deep, thick)
    side = 1.0 if w['outer'] else np.sign(np.median((eyes - w['a']) @ w['normal'])) if len(eyes) else np.sign(off) or 1.0
    before = side * off if b.label in LOOSE else 0.0
    b.center[:2] += w['normal'] * (side * max(before, deep / 2 + 0.005) - off)
    b.size[:2] = max(wide, 0.05), deep
    b.wall = w


def on_front(b: Box, boxes: List[Box], eyes: np.ndarray) -> bool:
    """What hangs on a cupboard is put flat on the side of it that the robot saw."""
    c = next((c for c in boxes if c.label in CLOSED and common(c, b, 0.12) > 0.5
              and c.size[2] > b.size[2] and c.z[1] > b.center[2]), None)
    if c is None or not len(eyes):
        return False
    look = c.axes @ (np.median(eyes, axis=0) - c.center[:2]) / c.size[:2]
    at = c.axes @ (b.center[:2] - c.center[:2])
    # the side it is nearest to, of those that face the robot
    k = min((k for k in (0, 1) if abs(look[k]) > 0.5), default=int(np.argmax(np.abs(look))),
            key=lambda k: abs(np.sign(look[k]) * c.size[k] / 2 - at[k]))
    wide, thick = 2 * b.reach(c.axes[1 - k]), min(FLAT[b.label], min(b.size[:2]))
    at[k] = np.sign(look[k]) * (c.size[k] / 2 + thick / 2)
    b.center[:2] = c.center[:2] + at @ c.axes
    b.yaw, b.size[:2] = c.yaw + (np.pi / 2 if k == 0 else 0.0), (wide, thick)
    return True


def ground(box: Dict) -> np.ndarray:
    """Points all over the floor below a box, 4 cm apart."""
    a, b = [np.linspace(-0.5, 0.5, max(2, int(n / 0.04))) * n for n in box['size'][:2]]
    c, s = np.cos(box['yaw']), np.sin(box['yaw'])
    return np.stack(np.meshgrid(a, b), -1).reshape(-1, 2) @ np.array([[c, s], [-s, c]]) + box['center'][:2]


def complete(b: Box, walls: List[Dict]) -> bool:
    """Its hidden sides, as Boxer guessed them (see boxer.py), but not through a wall."""
    whole = b.o.get('whole')
    if not whole:
        return False
    guess = Box({**b.o, **whole}, b.dots)
    turned = abs(np.sin(2 * (guess.yaw - b.yaw))) > 0.1
    if turned or np.any(np.abs(guess.center - b.center) > guess.size.max()):
        return False
    swap = int(abs(guess.axes[0] @ b.axes[0]) < 0.7)
    mid, half = b.axes @ (guess.center[:2] - b.center[:2]), guess.size[[swap, 1 - swap]] / 2
    own, more = b.size[:2] / 2, np.zeros((2, 2))
    for k in (0, 1):
        for n, sign in enumerate((-1, 1)):
            far = max(0.0, sign * mid[k] + half[k] - own[k])
            for w in walls:                     # one that this side would go through
                way = sign * b.axes[k]
                toward = abs(way @ w['normal'])
                t = (b.center[:2] - w['a']) @ w['along']
                if toward < 0.8 or not -0.1 < t < w['long'] + 0.1:
                    continue
                gap = -((b.center[:2] - w['a']) @ w['normal']) / (way @ w['normal'])
                if gap > 0:                     # it is on this side of the middle
                    far = min(far, max(0.0, gap - own[k]))
            more[k, n] = far
    if more.max() < 0.03:
        return False
    b.center[:2] += (more[:, 1] - more[:, 0]) / 2 @ b.axes
    b.size[:2] += more.sum(1)
    return True


def stand(b: Box, walls: List[Dict]):
    """4. Turned like its wall, its back at it."""
    found = wall_of(b, walls, BEHIND)
    if not found:
        return
    w, off = found
    if abs(np.sin(2 * (b.yaw - w['yaw']))) > np.sin(2 * np.radians(15)):
        return                                          # stands at an angle
    b.turn(w['yaw'])
    side, deep = 1.0 if w['outer'] else np.sign(off) or 1.0, b.reach(w['normal'])
    k = int(np.argmax(np.abs(b.axes @ w['normal'])))
    front = side * off + deep                           # its front stays where it was measured
    if front < 1.2 * deep:                              # the wall goes through its middle
        if not w['outer']:
            return
        front = 2 * deep
    b.size[k] = front
    b.center[:2] += w['normal'] * (side * front / 2 - off)
    b.wall = w


def indoors(b: Box, walls: List[Dict]):
    """What sticks through an outer wall is moved in: the walls are simplified, the boxes were measured."""
    for w in walls:
        t = (b.center[:2] - w['a']) @ w['along']
        if w['outer'] and 0 < t < w['long']:
            out = b.reach(w['normal']) - (b.center[:2] - w['a']) @ w['normal']
            if 0 < out < 0.6:
                b.center[:2] += w['normal'] * out


def cut(boxes: List[Box]):
    """5. Two that stick into each other a little end where they meet: half way."""
    def solid(b):
        return b.label in STORAGE
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            flat = a.label in FLAT and b.label in FLAT and a.wall is not None and a.wall is b.wall \
                and not {a.label, b.label} & LOOSE
            if not flat and not (solid(a) and solid(b)) and not (
                    a.label == b.label and same_kind(a.label, 'box')):
                continue
            if not common(a, b) > 0.01 or abs(np.sin(2 * (a.yaw - b.yaw))) > 0.2:
                continue
            ways = [np.array([*w, 0.0]) for w in a.axes] + [np.array([0, 0, 1.0])]
            into = []
            for k, way in enumerate(ways):
                ra = a.size[k] / 2
                rb = b.reach(way[:2]) if k < 2 else b.size[2] / 2
                into.append((ra + rb - abs((b.center - a.center) @ way), k, 2 * min(ra, rb)))
            if flat:                                    # not in depth
                into = [x for x in into if x[2] > 0.13 or x[1] == 2] or into
            deep, k, least = min(into)
            if not 0 < deep < 0.45 * least:
                continue                                # one is in the other: a box in a shelf
            way = ways[k] * np.sign((b.center - a.center) @ ways[k])
            kb = 2 if k == 2 else int(np.argmax(np.abs(b.axes @ way[:2])))
            for x, j, sign in ((a, k, -1), (b, kb, 1)):
                x.size[j] -= deep / 2
                x.center += way * sign * deep / 4


def arrange(scene: Dict, p: np.ndarray, segment: np.ndarray, eyes: np.ndarray,
            color: np.ndarray, seen: Optional[np.ndarray] = None) -> Tuple[Dict, np.ndarray]:
    """scene: as in scene.json. p, segment: the dots, and which object they are of. eyes [n, 2 or 3]:
    where the camera was. color [n, 3]: of the dots, 0..255.
    seen: when each dot was seen first, 0..1 of the way along eyes. Returns both, changed. The objects that are
    left keep their segment."""
    floor_z, yaw = scene['floor']['z'], scene['yaw']
    order = np.argsort(segment, kind='stable')
    at = np.searchsorted(segment[order], [[o['segment'], o['segment'] + 1] for o in scene['objects']] or [[0, 0]])
    boxes = [Box(o, order[a:b]) for o, (a, b) in zip(scene['objects'], at)]
    log: List[str] = []
    boxes = drop_reflections(boxes, p, eyes, yaw, floor_z, log)
    boxes = split_curtains(boxes, p, color, yaw, floor_z, log)
    found = scene['objects']
    real = np.where(segment >= 10, 0, segment)
    for b in boxes:
        real[b.dots] = b.o['segment']
    scene = {**scene, 'objects': [{**b.o, 'center': b.center.tolist(), 'size': b.size.tolist(), 'yaw': b.yaw}
                                  for b in boxes]}
    hung = [o['segment'] for o in scene['objects'] if kind(o['label']) in FLAT]
    tall = [w['z'][1] for w in scene['walls']] or [floor_z + 2.5]
    ceiling = (scene.get('ceiling') or {}).get('z') or float(np.median(tall))
    standing = [o for o in scene['objects'] if o['segment'] not in hung and np.prod(o['size']) > 0.04
                and o['center'][2] - o['size'][2] / 2 < floor_z + 0.35]
    room = np.isin(real, [1, 3]) | (real >= 10) & ~np.isin(real, hung)
    # where the hidden part of a thing is, there is room too
    large = [o for o in standing if o.get('whole') and np.any(np.array(o['whole']['size'][:2]) - o['size'][:2] > MUCH)]
    hidden = [ground(o['whole']) for o in large]
    standing = [{**o, **o['whole']} if o in large else o for o in standing]     # and no inner wall goes through it
    known = np.concatenate([p[room, :2], eyes[:, :2], *hidden])
    looks = None
    if seen is not None and eyes.shape[1] == 3 and len(eyes) > 1:
        some = np.random.default_rng(0).permutation(len(p))[:LOOKS]
        k = seen[some] * (len(eyes) - 1)
        looks = p[some], np.stack([np.interp(k, np.arange(len(eyes)), eyes[:, c]) for c in range(3)], 1)
    scene = {**scene, 'walls': close_walls(scene['walls'], yaw, known,
                                           p[(real == 2) | np.isin(real, hung), :2], floor_z, ceiling,
                                           eyes[:, :2], standing,
                                           [o for o in scene['objects'] if o.get('glass') == 'upright'], hidden,
                                           p[real == 1, :2], looks)}
    walls = lines(scene['walls'])
    boxes = join(boxes, p, yaw, floor_z, log)
    log += [f'{b.o["name"]} is too small for that' for b in boxes if not possible(b)]
    boxes = [b for b in boxes if possible(b)]
    away = [b for b in boxes if outside(b.center[:2], scene['walls'])
            > (2 * OUTDOORS if b.label in STORAGE else OUTDOORS)]     # the wall may be at a cupboard's front
    log += [f'{b.o["name"]} is outside of the rooms' for b in away]
    boxes = [b for b in boxes if b not in away]
    for b in boxes:
        was = b.size.copy()
        if complete(b, walls):
            log.append(f'{b.o["name"]} has hidden sides: {was[0]:.2f} x {was[1]:.2f} m -> '
                       f'{b.size[0]:.2f} x {b.size[1]:.2f} m')
    for b in boxes:
        if b.label in ALONG_WALL:
            stand(b, walls)
    for b in boxes:
        if b.o.get('glass') == 'upright':       # measured at its frame: the wall came to it
            near = wall_of(b, walls, 0.15)
            b.wall = near and near[0]
        elif b.label == 'window' and (b.o.get('glass') or in_roof(b, p)):
            log.append(f'{b.o["name"]} is in a sloping roof and stays as it was measured')
        elif b.label in FLAT:
            near = eyes[np.linalg.norm(eyes[:, :2] - b.center[:2], axis=1) < 4, :2]
            if b.label not in ON_FRONT or not on_front(b, boxes, near):
                hang(b, walls, near, p)
        else:
            indoors(b, walls)
    # panes that are neither thin nor on a wall were seen through or in a reflection
    ghosts = [b for b in boxes if b.label in ('mirror', 'window', 'picture') and b.ghost]
    log += [f'{b.o["name"]} is not flat and on no wall' for b in ghosts]
    boxes = [b for b in boxes if b not in ghosts]
    boxes = join(boxes, p, yaw, floor_z, log)           # on the wall more of them meet
    cut(boxes)
    for line in log:
        LOG.info('  %s', line)

    out = np.where(segment >= 10, 0, segment).astype(segment.dtype)
    rank = {o['segment']: k for k, o in enumerate(found)}         # new ones last
    boxes.sort(key=lambda b: rank.get(b.o['segment'], b.o['segment'] + len(rank)))
    total: Dict[str, int] = {}
    for b in boxes:
        out[b.dots] = b.o['segment']
        total[b.o['label']] = total.get(b.o['label'], 0) + 1
    number: Dict[str, int] = {}
    objects = []
    for b in boxes:
        label = b.o['label']
        number[label] = number.get(label, 0) + 1
        name = label.capitalize() + (f' {number[label]}' if total[label] > 1 else '')
        objects.append({**b.o, 'name': name, 'center': np.round(b.center, 3).tolist(),
                        'size': np.round(b.size, 3).tolist(), 'yaw': round(b.yaw, 4)})
    LOG.info('Walls: %d around the rooms, %d inside', sum(w['outer'] for w in walls),
             sum(not w['outer'] for w in walls))
    LOG.info('Boxes arranged: %d of %d objects are left, %d on or along a wall', len(objects),
             len(found), sum(b.wall is not None for b in boxes))
    return {**scene, 'objects': objects, 'arranged': True}, out
