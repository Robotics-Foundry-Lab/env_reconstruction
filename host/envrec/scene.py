"""What is in the point cloud: floor, walls, ceiling and identified objects with 3D boxes.

  1. objects.py finds objects in the photos and gives a mask for each
  2. each mask is lifted onto the dots that this photo really sees; masks of the same thing in
     several photos are merged into one object, and the photos vote on every dot
  3. names.py looks at the best photos of each object and names it; pieces of one thing are joined
  4. floor, walls and ceiling are fitted as planes to what is not furniture
  5. mirrors, screens and windows, which the depth camera can't measure, are closed, see panes.py;
     what was only seen through a window is removed, see windows.py
  6. each object gets an upright box, turned to fit
  7. the boxes are made to fit together and to the walls, see arrange.py

Works on a finished cloud.ply and needs no NVBLOX. Results, uploaded next to the cloud:
  scene.json   planes, objects (label, box, size), facts for the web UI
  points.bin   per dot, in the order of cloud.ply: uint16 segment, then for all dots uint16 "first
               seen" (0..65535 along the camera path in meta.json) for the replay
  photo_*.jpg  the photos that show the objects best, number = position in the camera path; which
               ones belong to an object, and its outline in them, is under "views" in scene.json
"""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import label as label_cells
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .arrange import arrange, kind, STORAGE, upright_box
from .bagdata import distances_of, open_recording
from .export import write_cloud, write_photos
from .geometry import invert, Near, rotation_angle, visited
from .measured import Measured, missing, smooth, tidy, tolerance
from .panes import close_panes
from .windows import behind, box_of, up_to_window
from .path import built_path, parts_of, posed_photos

LOG = logging.getLogger('envrec.scene')

MEASURED_CLOUD = 'cloud_nvblox.ply'     # as NVBLOX made it, if the analysis added to cloud.ply
PREVIOUS = 'previous'           # folder of the analysis before this one, see restore()
OTHER, FLOOR, WALL, CEILING, FIRST_OBJECT = 0, 1, 2, 3, 10
OBJECT_PHOTOS = 15              # searched for objects per 2 m x 2 m that the camera was in, at least 200
VIEWS = 3                       # photos per object for the web UI
VIEW_ANGLES = (30, 20, 10)      # deg: they look from directions this far apart, the first that gives enough
SURE_WINDOW = 5     # photos that must show a window if no gap for it was found
SURE_FIND = 0.6    # score from which the detector's word counts more than an unsure other name
NEAR_WALL = 0.05   # m: dots this close to a wall belong to it, not to the furniture before it
# Things that are part of a wall or lie flat on the floor: they keep the dots of that surface
FLAT = {'door', 'window', 'curtain', 'mirror', 'radiator', 'picture', 'rug', 'whiteboard'}
# Low, wide things are half hidden behind others, and their masks often show only the thing in front.
# For them the whole box counts in each photo: what lies in it from all sides is the thing.
WHOLE_BOX = {'bed', 'sofa'}
# Different words for what may be the same thing: the photos vote on the word
ALIKE = [{'chair', 'office chair', 'armchair', 'stool'}, {'table', 'desk'}, {'sofa', 'armchair', 'bed'},
         {'cabinet', 'wardrobe', 'shelf', 'refrigerator', 'chest of drawers'},
         {'box', 'trash bin', 'suitcase', 'basket'}, {'tv', 'monitor', 'laptop'},
         {'clothes', 'backpack', 'bag', 'pillow', 'blanket'}, {'window', 'mirror'}]


# Large things with one name that touch each other are pieces of one: a rug behind table legs, the seat
# and the foot of an office chair. Not so pictures, boxes or toys, they often stand side by side
ONE_PIECE = {'bed', 'pet bed', 'sofa', 'rug', 'desk', 'table', 'wardrobe', 'office chair', 'radiator', 'curtain',
             'person'}


def read_cloud(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read a cloud.ply written by export.py."""
    raw = path.read_bytes()
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    data = np.frombuffer(raw[end:], [('p', '<f4', 3), ('c', 'u1', 3)])
    return data['p'].astype(np.float64), data['c'].copy()


def normals(p: np.ndarray, eyes: np.ndarray, k: int = 20) -> np.ndarray:
    """Surface direction at every dot, towards the closest camera."""
    tree, n = cKDTree(p), np.empty_like(p)
    for a in range(0, len(p), 500000):          # in parts, a building needs too much memory at once
        _, j = tree.query(p[a:a + 500000], k=min(k, len(p)), workers=-1)
        q = p[j] - p[j].mean(1, keepdims=True)
        _, vec = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))
        n[a:a + 500000] = vec[:, :, 0]
    to_eye = eyes[cKDTree(eyes).query(p, workers=-1)[1]] - p
    return n * np.where(np.einsum('ij,ij->i', n, to_eye) < 0, -1, 1)[:, None]


# How far apart the pieces of a thing may be, m: half as far as the largest one is long, within these limits.
# What often stands behind other things may have larger gaps, and glass has no dots between its frame
GAP = (0.25, 0.5)
UPRIGHT_GAP = 1.0
HIDDEN_GAP = {'sofa': 1.5, 'bed': 1.5, 'desk': 1.0, 'table': 1.0, 'rug': 1.0, 'window': 1.0, 'mirror': 1.0,
              'chair': 0.4, 'office chair': 0.4, 'armchair': 0.4,
              **{word: 0.6 for word in STORAGE | {'curtain', 'radiator'}}}


class View:
    """The cloud as one camera sees it: which dots are not hidden, and pixel and distance of these."""

    def __init__(self, p: np.ndarray, near: Near, T: np.ndarray, K: np.ndarray, size, voxel: float,
                 scale: int = 4, max_depth: float = 6.0):
        W = invert(T)
        corner = np.maximum(K[:2, 2], np.array(size) - K[:2, 2]) / K[[0, 1], [0, 1]]
        around = near(T[:3, 3], max_depth * np.sqrt(1 + corner @ corner) + 0.1)
        q = p[around] @ W[:3, :3].T + W[:3, 3]
        z = np.maximum(q[:, 2], 1e-3)
        u = q[:, 0] / z * K[0, 0] + K[0, 2]
        v = q[:, 1] / z * K[1, 1] + K[1, 2]
        self.focal, (w, h) = K[0, 0], size
        inside = ((q[:, 2] > 0.15) & (z < max_depth) & (u >= 0) & (u < w - 1)
                  & (v >= 0) & (v < h - 1))
        i = np.nonzero(inside)[0]
        i = i[np.argsort(-z[i])]             # the nearest is written last
        gw, gh = w // scale + 1, h // scale + 1
        front = np.full((gh, gw), np.inf)
        gu, gv = u[i] / scale, v[i] / scale
        # each dot covers its size on the picture, or things behind would shine through the gaps
        r = np.clip(np.ceil(0.75 * voxel * K[0, 0] / scale / z[i] - 0.5), 0, 8).astype(int)
        for radius in np.unique(r):
            sel = r == radius
            layer = np.full((gh, gw), np.inf)
            for du in range(-radius, radius + 1):
                for dv in range(-radius, radius + 1):
                    a = np.clip(gu[sel].astype(int) + du, 0, gw - 1)
                    b = np.clip(gv[sel].astype(int) + dv, 0, gh - 1)
                    now = np.full((gh, gw), np.inf)
                    now[b, a] = z[i][sel]
                    layer = np.minimum(layer, now)
            front = np.minimum(front, layer)
        margin = 2.0 * voxel + 0.015 * z[i]
        ok = z[i] <= front[gv.astype(int), gu.astype(int)] + margin
        i = np.sort(i[ok])
        self.index = around[i].astype(np.int32)     # the dots this camera sees
        self.u, self.v, self.z = u[i], v[i], z[i]   # of these

    def only(self, use: np.ndarray) -> 'View':
        out = copy.copy(self)
        out.index, out.u, out.v, out.z = self.index[use], self.u[use], self.v[use], self.z[use]
        return out


def pieces(p: np.ndarray, reach: float) -> np.ndarray:
    """Number of the connected piece of each point, 0 is the largest."""
    pairs = cKDTree(p).query_pairs(reach, output_type='ndarray')
    n = len(p)
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, piece = connected_components(graph, directed=False)
    order = np.argsort(-np.bincount(piece))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[piece]


def together(p: np.ndarray, piece: np.ndarray, keep: np.ndarray, label: str) -> np.ndarray:
    """Which of the pieces to keep are near enough to the largest one, or to another that is, to be the same
    thing. What a mask showed through a door or between chair legs can be metres away from it. Above and below
    it more is allowed: a lamp's pole is easily missed."""
    keep = keep.copy()
    main = p[piece == 0]
    reach = HIDDEN_GAP.get(kind(label)) or float(np.clip(0.5 * np.ptp(main, axis=0).max(), *GAP))
    left, new = {int(k) for k in np.nonzero(keep)[0]} - {0}, [main]
    low, high = main.min(0) - (0.05, 0.05, UPRIGHT_GAP), main.max(0) + (0.05, 0.05, UPRIGHT_GAP)
    over = {k for k in left if np.all((p[piece == k] > low) & (p[piece == k] < high), axis=1).mean() > 0.9}
    new += [p[piece == k] for k in over]
    left -= over
    while left and new:
        tree = cKDTree(np.concatenate(new))
        near = [k for k in left if tree.query(p[piece == k], distance_upper_bound=reach)[0].min() < reach]
        new = [p[piece == k] for k in near]
        left -= set(near)
    keep[list(left)] = False
    return keep


def alike(a: str, b: str) -> bool:
    return a == b or any(a in group and b in group for group in ALIKE)


def box_masks(found: List[Dict]) -> List[Dict]:
    """Replace the masks of WHOLE_BOX things by their box without the other things in it."""
    for d in found:
        if d['label'] in WHOLE_BOX:
            x0, y0, x1, y1 = [max(0, int(v)) for v in d['box']]
            mask = np.zeros_like(d['mask'])
            mask[y0:y1, x0:x1] = True
            for other in found:
                if other['label'] not in WHOLE_BOX | {'clothes', 'pillow', 'blanket'}:
                    mask &= ~other['mask']
            d['mask'], d['rough'] = mask, True
    return found


def lift(p: np.ndarray, view: View, mask: np.ndarray, voxel: float, sure: bool = False) -> np.ndarray:
    """Dots under a mask. Its edge often covers a bit of what is behind: that is a piece of its own.
    sure: the distance of the dots was compared with the depth image."""
    view = view.only(mask[view.v.astype(int), view.u.astype(int)])
    if len(view.index) < 15:
        return view.index[:0]
    # What a mask runs into behind the thing: nothing is much deeper than it looks wide or high
    near = np.percentile(view.z, 10)
    looks = max(np.ptp(np.percentile(view.u, [2, 98])), np.ptp(np.percentile(view.v, [2, 98])))
    view = view.only(view.z < near + 0.3 + 1.5 * looks * near / view.focal)
    piece = pieces(p[view.index], 3.5 * voxel)
    count = np.bincount(piece)
    least = max(4, 0.02 * count[0]) if sure else 0.1 * count[0]
    depth = np.array([np.median(view.z[piece == k]) if count[k] >= least else np.inf
                      for k in range(len(count))])
    # thin things fall apart: keep larger pieces that are not clearly behind the main one
    keep = (count >= least) & (depth < depth[0] + 0.35)
    return view.index[keep[piece]]


class Found(NamedTuple):
    """One detection of a thing."""

    photo: int
    mask: np.ndarray    # packed bits
    word: str
    score: float
    dots: np.ndarray    # the dots under the mask
    rough: bool         # the mask is only a box, see WHOLE_BOX


def around(packed: np.ndarray, size) -> Tuple[int, int, int, int]:
    """x0 y0 x1 y1 of a packed mask."""
    w, h = size
    x, y, wide, high = cv2.boundingRect(np.unpackbits(packed, count=w * h).reshape(h, w))
    return x, y, x + wide, y + high


class Thing:
    """An object, seen in one or more photos."""

    def __init__(self):
        self.where = np.zeros(0, np.int32)      # the dots that were under the mask in any photo
        self.inside = np.zeros(0, np.float32)   # how often each of them was
        self.low, self.high = np.full(3, np.inf), np.full(3, -np.inf)   # they lie between
        self.dots = self.where                  # those that belong to it
        self.words: Dict[str, float] = {}
        self.photos: List[int] = []
        self.scores: List[float] = []
        self.found: List[Found] = []
        self.glass = None                       # of a window, see windows.py

    def count(self, dots, votes):
        where = np.union1d(self.where, dots)
        inside = np.zeros(len(where), np.float32)
        inside[np.searchsorted(where, self.where)] = self.inside
        inside[np.searchsorted(where, dots)] += votes
        self.where, self.inside = where, inside

    def add(self, dots, low, high, photo, word, score, mask, rough=False):
        self.count(dots, score)
        self.low, self.high = np.minimum(self.low, low), np.maximum(self.high, high)
        self.words[word] = self.words.get(word, 0) + score
        if photo not in self.photos:
            self.photos.append(photo)
        self.scores.append(score)
        self.found.append(Found(photo, np.packbits(mask), word, score, dots, rough))

    def merge(self, other):
        self.count(other.where, other.inside)
        self.low, self.high = np.minimum(self.low, other.low), np.maximum(self.high, other.high)
        for word, score in other.words.items():
            self.words[word] = self.words.get(word, 0) + score
        self.photos = sorted(set(self.photos) | set(other.photos))
        self.scores += other.scores
        self.found += other.found

    def best_views(self, photos: List[Dict], size, count: int = 3) -> List[Tuple[int, np.ndarray]]:
        """The photos that show it best: large, sharp and not cut off by the picture's edge."""
        w, h = size
        clear = np.median([f['sharpness'] for f in photos])
        best: Dict[int, Tuple[float, np.ndarray]] = {}
        for k, packed, *_ in self.found:
            m = np.unpackbits(packed, count=w * h).reshape(h, w).astype(bool)
            cut = m[0].mean() + m[-1].mean() + m[:, 0].mean() + m[:, -1].mean()
            value = (np.sqrt(min(m.mean(), 0.15)) * min(1.0, photos[k]['sharpness'] / clear)
                     / (1 + 2 * cut))
            if k not in best or value > best[k][0]:
                best[k] = (value, m)
        order = sorted(best, key=lambda k: -best[k][0])[:count]
        return [(k, best[k][1]) for k in order]

    def overlap(self, here: np.ndarray, count: int) -> Tuple[float, float]:
        """Common dots with the count dots marked in here, as share of the smaller one and of both
        together."""
        both = np.count_nonzero(here[self.where])
        return (both / max(1, min(count, len(self.where))),
                both / max(1, count + len(self.where) - both))

    @property
    def word(self) -> str:
        return max(self.words, key=self.words.get)


def overlap(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Common dots as share of the smaller one and of both together."""
    both = len(np.intersect1d(a, b, True))
    return both / max(1, min(len(a), len(b))), both / max(1, len(a) + len(b) - both)


class Boxes:
    """Bounds of all things so far, to compare a thing only with those it can have dots in common with:
    a building has thousands."""

    def __init__(self):
        self.box = np.zeros((64, 6))

    def set(self, k: int, low, high):
        if k >= len(self.box):
            self.box = np.concatenate([self.box, np.zeros_like(self.box)])
        self.box[k] = [*low, *high]

    def meet(self, n: int, low, high) -> np.ndarray:
        box = self.box[:n]
        return np.nonzero(np.all((box[:, :3] <= high) & (box[:, 3:] >= low), axis=1))[0]


def gather(p: np.ndarray, photos: List[Dict], K: np.ndarray, size, voxel: float,
           find: Callable[[Dict], List[Dict]], room: np.ndarray, measured=None,
           windows: Optional[List] = None) -> List[Thing]:
    """One Thing per real object from the detections of all photos. room: dots of floor and walls.
    measured: depth images to compare with, see measured.py. windows: gets every window in a photo, also
    those that are no thing, as the cloud has no dots in a clean gap."""
    things, sees, near, boxes = [], [], Near(p), Boxes()
    here = np.zeros(len(p), bool)               # marks the dots of one find or thing at a time
    last = time.time()
    for k, photo in enumerate(photos):
        if time.time() - last > 10:
            last = time.time()
            LOG.info('  objects: photo %d of %d', k + 1, len(photos))
        view = View(p, near, photo['T'], K, size, voxel)
        if measured:
            off = measured.off(photo, p[view.index])
            hidden = off > tolerance(view.z)    # by something that the cloud misses
            wrong = off < -tolerance(view.z)    # the photo looks through this dot
            sees.append(view.index[~hidden])
            view = view.only(~hidden & ~wrong)
        else:
            sees.append(view.index)
        free = view.only(~room[view.index])
        for d in sorted(box_masks(find(photo)), key=lambda d: -d['score']):
            # without floor and walls: they would connect a thing with others far behind it
            dots = lift(p, view if d['label'] in FLAT else free, d['mask'], voxel, bool(measured))
            if windows is not None and d['label'] == 'window':
                windows.append(Found(k, np.packbits(d['mask']), 'window', d['score'], dots, False))
            if len(dots) < 30:
                continue
            here[dots] = True
            low, high = p[dots].min(0), p[dots].max(0)
            best, best_share = None, 0.25
            for m in boxes.meet(len(things), low, high):
                t = things[m]
                if k in t.photos and t.word == d['label']:
                    # two of a kind in one photo are two things, unless the masks overlap a lot
                    if t.overlap(here, len(dots))[0] < 0.6:
                        continue
                share, union = t.overlap(here, len(dots))
                if (alike(d['label'], t.word) or union > 0.5) and share > best_share:
                    best, best_share = m, share
            here[dots] = False
            if best is None:
                best = len(things)
                things.append(Thing())
            t = things[best]
            t.add(dots, low, high, k, d['label'], d['score'], d['mask'], d.get('rough', False))
            boxes.set(best, t.low, t.high)
    # what looked like two things from different sides may have grown together
    merged = True
    while merged:
        merged = False
        for a in range(len(things)):
            if a >= len(things):                # they become fewer on the way
                break
            t = things[a]
            here[t.where] = True
            # from the last to the first, as t may grow and they become fewer on the way
            b = len(things)
            while b > a + 1:
                meet = boxes.meet(b, t.low, t.high)
                b = int(meet[-1])
                if b <= a:
                    break
                share, union = things[b].overlap(here, len(t.where))
                if (alike(t.word, things[b].word) and share > 0.4) or union > 0.5:
                    t.merge(things.pop(b))
                    boxes.box[b:-1] = boxes.box[b + 1:]
                    boxes.set(a, t.low, t.high)
                    here[t.where] = True
                    merged = True
            here[t.where] = False
    looks = np.zeros(len(p), np.float32)
    for t in things:
        # votes of the photos that show this thing at all and see the dot
        for k in t.photos:
            looks[sees[k]] += np.mean(t.scores)
        votes = looks[t.where]
        for k in t.photos:
            looks[sees[k]] = 0
        share = np.where(votes > 0, t.inside / np.maximum(votes, 1e-6), 0)
        t.dots = t.where[(share > (0.6 if t.word in WHOLE_BOX else 0.4)) & (t.inside > 0)]
    return things


def outline(mask: np.ndarray, rough: bool = False) -> List[List[List[float]]]:
    """The mask's outline as polygons, x and y as 0..1 of the photo. rough: only a box around it."""
    mask = mask.astype(np.uint8)
    h, w = mask.shape
    if rough:
        x, y, bw, bh = cv2.boundingRect(mask)
        lines = [np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]])]
    else:
        lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        largest = max(map(cv2.contourArea, lines), default=0)
        lines = [cv2.approxPolyDP(c, 1.5, True)[:, 0] for c in lines
                 if cv2.contourArea(c) >= max(0.03 * largest, 1)]
    return [np.round(c / [w, h], 4).tolist() for c in lines if len(c) > 2]


def pick_views(thing: Thing, dots: np.ndarray, center, photos: List[Dict], size) -> List[Dict]:
    """The surest detections behind an object that look at it from clearly different directions.
    dots: the dots the object has in the end. If it was only seen from about one side, the photos
    that differ most fill up the VIEWS. turn: degrees between the directions of a photo and the first."""
    mine = [f for f in thing.found if np.isin(f.dots, dots).mean() > 0.3] or thing.found
    best: Dict[int, Found] = {}
    for f in sorted(mine, key=lambda f: -f.score):
        best.setdefault(f.photo, f)
    mine = list(best.values())
    ways = np.array([np.asarray(center) - photos[f.photo]['T'][:3, 3] for f in mine])
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-6)
    apart = np.degrees(np.arccos(np.clip(ways @ ways.T, -1, 1)))
    for angle in VIEW_ANGLES:
        chosen: List[int] = []
        for i in range(len(mine)):
            if len(chosen) < VIEWS and np.all(apart[i, chosen] > angle):
                chosen.append(i)
        if len(chosen) == VIEWS:
            break
    while len(chosen) < min(VIEWS, len(mine)):
        rest = [i for i in range(len(mine)) if i not in chosen]
        chosen.append(max(rest, key=lambda i: apart[i, chosen].min()))
    w, h = size
    return [{'photo': photos[mine[i].photo]['number'], 'label': mine[i].word,
             'score': round(float(mine[i].score), 2), 'turn': round(float(apart[i, chosen[0]])),
             'outline': outline(np.unpackbits(mine[i].mask, count=w * h).reshape(h, w), mine[i].rough)}
            for i in chosen]


def touching(p: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float) -> bool:
    if not len(a) or not len(b) or np.any(p[a].min(0) > p[b].max(0) + reach) \
            or np.any(p[b].min(0) > p[a].max(0) + reach):
        return False
    return bool(cKDTree(p[a]).query(p[b], distance_upper_bound=reach)[0].min() < reach)


def inside(p: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float = 0.15) -> bool:
    """Does b lie in the box around a, but for a few dots?"""
    return bool(np.all((p[b] > p[a].min(0) - reach) & (p[b] < p[a].max(0) + reach), axis=1).mean() > 0.95)


def enough(thing: Thing, quick: bool) -> bool:
    """Seen often enough to be believed: in two photos; in one that is sure if photos were skipped."""
    return len(thing.photos) >= 2 or quick and max(thing.scores) >= SURE_FIND


def give_names(p: np.ndarray, things: List[Thing], photos: List[Dict], size, voxel: float,
               name: Callable, quick: bool = False) -> List[Thing]:
    """Name each thing from its best photos; join pieces of one thing, drop what is nothing.
    name: [(photo, mask)], the detector's words -> (name, only a piece?, how sure), see names.py."""
    named: List[Thing] = []
    loose: List[Thing] = []
    last = time.time()
    things = [t for t in things if enough(t, quick) and len(t.dots) >= 25]
    for n, t in enumerate(things):
        if time.time() - last > 10:
            last = time.time()
            LOG.info('  names: object %d of %d', n + 1, len(things))
        guess = sorted(t.words, key=t.words.get, reverse=True)[:3]
        word, piece, sure = name([(photos[k], m) for k, m in t.best_views(photos, size)], guess)
        LOG.debug('%s -> %s%s %.2f', guess, 'part of ' if piece else '', word or 'nothing', sure)
        known = any(word == g or alike(word, g) for g in guess)
        if len(t.photos) >= (1 if quick else 3) and np.mean(sorted(t.scores)[-5:]) >= SURE_FIND:
            # a sure find is only renamed by a surer name, and only dropped if it is surely nothing
            if not word and sure > 0.7:
                continue
            if t.words.get('person', 0) > 0.5 * t.words[guess[0]]:
                word, piece = 'person', False       # and not the clothes they wear
            elif sure >= 0.25 and (word == guess[0] or alike(word, guess[0])):
                piece = False
            elif sure < (0.7 if piece else 0.9):
                word, piece = guess[0], False
        # few photos, an unsure detector and an unsure name together are no object
        elif not word or sure < (0.25 if known else 0.5) \
                or sure * np.mean(t.scores) * len(t.photos) < 0.8:
            continue
        t.words = {word: sum(t.words.values())}
        (loose if piece else named).append(t)
    order = sorted(named, key=lambda t: -len(t.dots))
    out: List[Thing] = []
    for t in order + loose:
        for whole in out:
            if (whole.word == t.word or {whole.word, t.word} == {'desk', 'table'}) and (
                    overlap(whole.dots, t.dots)[0] > 0.25
                    or (inside(p, whole.dots, t.dots) if t in loose else t.word in ONE_PIECE)
                    and touching(p, whole.dots, t.dots, 4 * voxel)):
                dots = np.union1d(whole.dots, t.dots)
                word = max(whole, t, key=lambda x: len(x.photos)).word
                whole.merge(t)
                whole.words = {word: sum(whole.words.values())}
                whole.dots = dots
                break
        else:
            if t not in loose:          # a piece of something that was not found itself says little
                out.append(t)
    return out


def same_wall(ends: np.ndarray, wall: Dict) -> bool:
    """A second, nearly parallel plane through a wall that was found already."""
    a, b = wall['ends']
    along = (b - a) / np.linalg.norm(b - a)
    way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    t = np.sort((ends - a) @ along)
    common = min(t[1], np.linalg.norm(b - a)) - max(t[0], 0)
    return bool(abs(along @ way) > 0.94 and common > 0.3 * (t[1] - t[0])
                and np.abs(ends.mean(0) @ wall['normal'] - wall['d']) < 0.3)


def fit_walls(p: np.ndarray, n: np.ndarray, use: np.ndarray, floor_z: float,
              voxel: float) -> List[Dict]:
    """Upright planes, the largest first: RANSAC on the dots with a level normal."""
    rng = np.random.default_rng(0)
    free = np.nonzero(use & (np.abs(n[:, 2]) < 0.3) & (p[:, 2] > floor_z + 0.1))[0]
    walls = []
    for _ in range(max(40, int(len(free) / 10000))):     # a building has more walls than a flat
        if len(free) < 0.4 / voxel ** 2:
            break
        xy, nn = p[free, :2], n[free, :2] / np.linalg.norm(n[free, :2], axis=1, keepdims=True)
        sample = rng.choice(len(free), 400)
        some = rng.choice(len(free), min(len(free), 20000), replace=False)
        away = np.abs((xy[some] @ nn[sample].T) - np.einsum('ij,ij->i', xy[sample], nn[sample]))
        hits = ((away < 0.04) & (nn[some] @ nn[sample].T > 0.9)).sum(0)
        s = sample[hits.argmax()]
        normal, d = nn[s], xy[s] @ nn[s]
        for _ in range(3):                      # refine on all its dots
            on = (np.abs(xy @ normal - d) < 0.05) & (nn @ normal > 0.85)
            c = xy[on].mean(0)
            _, vec = np.linalg.eigh(np.cov((xy[on] - c).T))
            normal = vec[:, 0] * np.sign(vec[:, 0] @ normal)
            d = c @ normal
        along = np.array([-normal[1], normal[0]])
        t, z = xy[on] @ along, p[free[on], 2]
        # one line can pass through several walls: split at gaps of 60 cm, on a 10 cm grid
        cells = np.zeros((int(np.ptp(t) / 0.1) + 1, int((z.max() - floor_z) / 0.1) + 2), bool)
        a, b = ((t - t.min()) / 0.1).astype(int), ((z - floor_z) / 0.1).astype(int)
        cells[a, b] = True
        columns = cells.sum(1) >= 2
        part, count = label_cells(np.convolve(columns, np.ones(5), 'same') > 0)
        for k in range(1, count + 1):
            mine = part[a] == k
            area = cells[part == k].sum() * 0.01
            if mine.sum() < 50:
                continue
            lo, hi = np.percentile(t[mine], [0.5, 99.5])
            zlo, zhi = np.percentile(z[mine], [1, 99])
            # a real wall fills its rectangle; planes through clutter are mostly holes
            filled = area / max((hi - lo) * (zhi - zlo), 1e-6)
            ends = normal * d + np.array([[lo], [hi]]) * along
            if (hi - lo > 0.4 and zhi - zlo > 0.9 and area > 0.6 and filled > 0.3
                    and not any(same_wall(ends, w) for w in walls)):
                walls.append({'normal': normal, 'd': d, 'ends': ends, 'z': (zlo, zhi),
                              'area': area, 'filled': filled})
        free = free[~on]
    # Walls stand square to each other. What is slanted must be large and complete to be believed
    yaw = room_angle(walls)
    return [w for w in walls if w['filled'] > 0.6 and w['area'] > 1.5 or abs(
        (np.arctan2(*(w['ends'][1] - w['ends'][0])[::-1]) - yaw + np.pi / 4) % (np.pi / 2)
        - np.pi / 4) < np.radians(12)]


def near_wall(p: np.ndarray, walls: List[Dict], reach: float) -> np.ndarray:
    out = np.zeros(len(p), bool)
    for w in walls:
        a, b = w['ends']
        along = (b - a) / np.linalg.norm(b - a)
        t = (p[:, :2] - a) @ along
        out |= ((np.abs(p[:, :2] @ w['normal'] - w['d']) < reach) & (t > -reach)
                & (t < np.linalg.norm(b - a) + reach))
    return out


def room_angle(walls: List[Dict]) -> float:
    """Direction most walls run in, -45..45 degrees, in rad."""
    if not walls:
        return 0.0
    a = np.array([np.arctan2(*(w['ends'][1] - w['ends'][0])[::-1]) for w in walls])
    return float(np.angle(np.sum(np.exp(4j * a) * [w['area'] for w in walls])) / 4)


def first_seen(p: np.ndarray, poses: np.ndarray, stamps: np.ndarray, photo_stamps: np.ndarray,
               K: np.ndarray, size, voxel: float, max_depth: float) -> np.ndarray:
    """When the depth camera first saw each dot, as position 0..1 between the photos of the path."""
    when, near = np.full(len(p), np.inf), Near(p)
    use, last = [], None
    for T, t in zip(poses, stamps):
        if last is not None and (0 <= t - last[1] < 0.3 or (    # while the robot stands nothing new comes
                np.linalg.norm(T[:3, 3] - last[0][:3, 3]) < 0.03
                and rotation_angle(T[:3, :3].T @ last[0][:3, :3]) < 0.03)):
            continue
        last = T, t
        use.append(last)

    def sees(pose):
        return View(p, near, pose[0], K, size, voxel, scale=4, max_depth=max_depth).index, pose[1]
    with ThreadPoolExecutor(6) as pool:
        for k in range(0, len(use), 60):        # in parts: what each one sees needs memory
            for i, t in pool.map(sees, use[k:k + 60]):
                when[i] = np.minimum(when[i], t)
    ok = np.isfinite(when)
    if not ok.any():
        return np.zeros(len(p))
    when[~ok] = when[ok][cKDTree(p[ok]).query(p[~ok])[1]]
    k = np.interp(when, photo_stamps, np.arange(len(photo_stamps)))
    return k / max(1, len(photo_stamps) - 1)


def complete(p, color, n, things: List[Thing], photos: List[Dict], measured: Measured, fixed: np.ndarray,
             floor_z: float, voxel: float, quick: bool):
    """Adds what the cloud misses of the things, and cleans up which dots are theirs. Returns the dots,
    their colours and normals, and how many are new."""
    solid = [t for t in things if t.word not in FLAT and enough(t, quick) and len(t.dots) >= 25]
    # large ones first, small ones keep their dots: as they are written into the segments
    order = sorted(range(len(things)), key=lambda k: -len(things[k].dots))
    owner = np.full(len(p), -1, np.int32)
    for k in order:
        owner[things[k].dots] = k
    parts = missing([t for t in solid if not any(f.rough for f in t.found)], p, n, (owner < 0) & ~fixed,
                    photos, measured, floor_z, voxel, quick)
    before = len(p)
    new_p, new_color = [p], [color]
    for t, (dots, rgb, have) in zip([t for t in solid if not any(f.rough for f in t.found)], parts):
        at = sum(map(len, new_p))
        t.dots = np.concatenate([t.dots, have, np.arange(at, at + len(dots))]).astype(np.int64)
        new_p.append(dots), new_color.append(rgb)
    p, color = np.concatenate(new_p), np.concatenate(new_color)
    added = len(p) - before
    n = np.concatenate([n, np.zeros((added, 3))])
    fixed = np.append(fixed, np.zeros(added, bool))
    owner = np.full(len(p), -1, np.int32)
    for k in order:
        owner[things[k].dots] = k
    clean = tidy(p, color, n, owner, fixed, voxel)
    for k in np.unique(np.concatenate([owner[owner != clean], clean[owner != clean]])):
        if k >= 0 and things[k].word not in FLAT:
            lost, won = np.nonzero((owner == k) & (clean != k))[0], np.nonzero((owner != k) & (clean == k))[0]
            things[k].dots = np.union1d(np.setdiff1d(things[k].dots, lost), won)
    LOG.info('%d dots added that the photos show and the cloud missed', added)
    return p, color, n, added


def analyse(p: np.ndarray, photos: List[Dict], K: np.ndarray, size, poses: np.ndarray,
            stamps: np.ndarray, depth_K: np.ndarray, depth_size, voxel: float, max_depth: float,
            find: Optional[Callable[[Dict], List[Dict]]] = None,
            max_photos: Optional[int] = None, name: Optional[Callable] = None, every: int = 1,
            color: Optional[np.ndarray] = None, depths: Optional[Callable] = None,
            hidden: Optional[Callable] = None):
    """find: gives the detections {'label', 'score', 'mask' [h,w]} in a photo, see objects.py.
    name: names a thing from its photos, see give_names(); without it the detector's words stay.
    every: search only every 2nd, 3rd, ... photo for a quick result.
    color, depths: colours of the dots, and gives the Measured of the photos that are searched. With
    them, what the cloud misses is added to it.
    hidden: finds out how large the objects are where no photo shows them, see boxer.py.
    Returns the scene, segment and "first seen" of each dot, and the dots and their colours."""
    n = normals(p, poses[:, :3, 3])

    # Floor: the lowest large level surface. The map frame starts on the floor, so close to 0
    level = (n[:, 2] > 0.9) & (np.abs(p[:, 2]) < 0.25)
    floor_z = 0.0
    if level.sum() > 200:
        count, edge = np.histogram(p[level, 2], bins=np.arange(-0.25, 0.26, 0.01))
        count = np.convolve(count, np.ones(3), 'same')
        if count.max() * voxel ** 2 > 0.5:      # m2, else the camera didn't see the floor
            floor_z = float(edge[count.argmax()] + 0.005)
    segment = np.full(len(p), OTHER, np.uint16)
    is_floor = (np.abs(p[:, 2] - floor_z) < 0.04) & (n[:, 2] > 0.7) | (p[:, 2] < floor_z - 0.02)

    things: List[Thing] = []
    measured = None
    if find:
        # blurred photos give wrong names; and more photos than this add time but no objects
        sharp = 0.3 * np.median([f['sharpness'] for f in photos])
        use = [{**f, 'number': k} for k, f in enumerate(photos) if f['sharpness'] >= sharp]
        max_photos = max_photos or max(200, OBJECT_PHOTOS * visited(poses))
        use = use[::int(np.ceil(len(use) / max_photos))]
        if every > 1:       # the sharpest of each few
            use = [max(use[k:k + every], key=lambda f: f['sharpness']) for k in range(0, len(use), every)]
            LOG.info('Quick result: only every %d. photo is searched, %d in total', every, len(use))
        room = is_floor | (n[:, 2] < -0.35) & (p[:, 2] > floor_z + 1.2)
        room |= near_wall(p, fit_walls(p, n, ~is_floor, floor_z, voxel), NEAR_WALL)
        measured, gaps = depths(use) if depths else None, []
        things = gather(p, use, K, size, voxel, find, room, measured, gaps)
        if name:
            things = give_names(p, things, use, size, voxel, name, every > 1)
    # Furniture fronts are upright planes too: walls are fitted without the identified furniture
    furniture = np.zeros(len(p), bool)
    for t in things:
        if t.word not in FLAT and enough(t, every > 1):
            furniture[t.dots] = True
    walls = fit_walls(p, n, ~furniture & ~is_floor, floor_z, voxel)
    is_wall = near_wall(p, walls, NEAR_WALL) & (np.abs(n[:, 2]) < 0.5) & ~is_floor
    is_ceiling = (n[:, 2] < -0.35) & (p[:, 2] > floor_z + 1.2) & ~is_wall
    # single dots with a downward normal are undersides of furniture, not a ceiling
    if is_ceiling.any():
        i = np.nonzero(is_ceiling)[0]
        piece = pieces(p[i], 3 * voxel)
        is_ceiling[i[np.bincount(piece)[piece] * voxel ** 2 < 0.3]] = False
    segment[is_wall], segment[is_ceiling], segment[is_floor] = WALL, CEILING, FLOOR
    if things and measured:
        p, color, n, added = complete(p, color, n, things, use, measured, is_floor | is_wall | is_ceiling,
                                      floor_z, voxel, every > 1)
        near = Near(p)

        def sees(k):
            view = View(p, near, use[k]['T'], K, size, voxel)
            return view.index, view.u.astype(int), view.v.astype(int)
        flat, flat_color, flat_n, windows, smear = close_panes(
            p, color, n, things, use, K, size, voxel, room_angle(walls), sees, measured.decode,
            lambda t: enough(t, every > 1), poses[:, :3, 3], gaps)
        p, color, n = np.r_[p, flat], np.r_[color, flat_color], np.r_[n, flat_n]
        added += len(flat)
        segment = np.append(segment, np.zeros(added, segment.dtype))
        is_floor, is_wall = [np.append(x, np.zeros(added, bool)) for x in (is_floor, is_wall)]
        gone = behind(p, windows, poses, depth_K, depth_size, max_depth,
                      lambda T: View(p, near, T, depth_K, depth_size, voxel, max_depth=max_depth).index)
        gone[:len(smear)] |= smear
        if gone.any():
            LOG.info('%d dots removed that were only seen through or in %d windows', gone.sum(), len(windows))
            for w in walls:         # those of the house opposite
                here = near_wall(p, [w], NEAR_WALL)
                w['gone'] = gone[here].mean() if here.any() else 0
            walls = [w for w in walls if w['gone'] < 0.6]
            left = np.cumsum(~gone) - 1
            for t in things:
                t.dots = left[t.dots[~gone[t.dots]]]
            p, color, n, segment, is_floor, is_wall = [x[~gone] for x in (p, color, n, segment, is_floor, is_wall)]
        more, more_color, more_n = up_to_window(p, color, walls, windows, use, measured.off, voxel)
        p, color, n = np.r_[p, more], np.r_[color, more_color], np.r_[n, more_n]
        segment = np.append(segment, np.full(len(more), WALL, segment.dtype))
        is_floor, is_wall = np.append(is_floor, np.zeros(len(more), bool)), np.append(is_wall, np.ones(len(more), bool))

    yaw, objects = room_angle(walls), []
    # small things are written last: the plant on the table stays a plant
    for t in sorted(things, key=lambda t: -len(t.dots)):
        word, flat = t.word, t.word in FLAT
        i = t.dots if flat else t.dots[~is_floor[t.dots] & ~is_wall[t.dots]]
        if len(i) < 25 or t.glass is None and not enough(t, every > 1):
            continue
        if word == 'window' and measured and t.glass is None and not (
                len(t.photos) >= SURE_WINDOW and np.mean(sorted(t.scores)[-5:]) >= SURE_FIND):
            LOG.info('  A window in %d photos is left out: no gap for it was found', len(t.photos))
            continue
        piece = pieces(p[i], 5 * voxel)
        count = np.bincount(piece)
        keep = count >= 0.15 * count[0]
        if measured:        # legs may be apart from what stands on them
            low, high = p[i[piece == 0], :2].min(0) - 0.05, p[i[piece == 0], :2].max(0) + 0.05
            inside = np.all((p[i, :2] > low) & (p[i, :2] < high), axis=1)
            keep |= (count >= 10) & (np.bincount(piece, inside) > 0.9 * count)
        i = i[together(p[i], piece, keep, word)[piece]]
        box = t.glass and box_of(t.glass) or upright_box(p[i], yaw, floor_z)
        if max(box['size']) < 0.08:
            continue
        score = float(np.mean(sorted(t.scores)[-5:]))
        objects.append({'label': word, 'score': score, 'photos': len(t.photos), 'dots': i, 'thing': t,
                        **box})
    kept: List[Dict] = []
    for o in objects:                           # the same place under another name: the surer one
        rival = next((k for k in kept if len(np.intersect1d(k['dots'], o['dots'], True))
                      > 0.6 * min(len(k['dots']), len(o['dots']))
                      and len(o['dots']) > 0.4 * len(k['dots'])), None)
        if rival is None:
            kept.append(o)
        elif o['score'] * o['photos'] > rival['score'] * rival['photos']:
            kept[kept.index(rival)] = o
    for k, o in enumerate(kept):
        segment[o['dots']] = FIRST_OBJECT + k
    if hidden and kept:
        near = Near(p)
        for o in kept:
            o['found'] = [(f.photo, around(f.mask, size)) for f in o['thing'].found]
        hidden(kept, p, use, lambda k: View(p, near, use[k]['T'], K, size, voxel))
    total: Dict[str, int] = {}
    for o in kept:
        total[o['label']] = total.get(o['label'], 0) + 1
    number: Dict[str, int] = {}
    listed = []
    for k, o in enumerate(kept):
        number[o['label']] = number.get(o['label'], 0) + 1
        name = o['label'].capitalize() + (f' {number[o["label"]]}' if total[o['label']] > 1 else '')
        listed.append({'segment': FIRST_OBJECT + k, 'name': name, 'label': o['label'],
                       'score': round(o['score'], 2), 'photos': o['photos'],
                       'center': np.round(o['center'], 3).tolist(),
                       'size': np.round(o['size'], 3).tolist(), 'yaw': round(float(o['yaw']), 4),
                       'views': pick_views(o['thing'], o['dots'], o['center'], use, size)})
        if 'whole' in o:                        # arrange.py makes the box so large
            w = o['whole']
            listed[-1]['whole'] = {'center': np.round(w['center'], 3).tolist(), 'size': np.round(w['size'], 3).tolist(),
                                   'yaw': round(float(w['yaw']), 4), 'photos': w['photos']}
        if o['thing'].glass is not None:        # its place is known, arrange.py doesn't move it
            listed[-1]['glass'] = 'upright' if box_of(o['thing'].glass) else 'roof'

    cell = np.unique(np.floor(p[segment == FLOOR][:, :2] / 0.05).astype(int), axis=0)
    level_top = p[(segment == CEILING) & (n[:, 2] < -0.95), 2]
    scene = {
        'version': 1, 'points': len(p), 'every': every, 'yaw': round(yaw, 4),
        'floor': {'z': round(floor_z, 3), 'area': round(len(cell) * 0.0025, 2)},
        'ceiling': {'z': round(float(np.median(level_top)), 2)}
        if len(level_top) * voxel ** 2 > 0.5 else None,
        'walls': [{'from': np.round(w['ends'][0], 3).tolist(), 'to': np.round(w['ends'][1], 3).tolist(),
                   'z': np.round(w['z'], 2).tolist(), 'area': round(float(w['area']), 2)}
                  for w in walls],
        'objects': listed,
    }
    seen = first_seen(p, poses, stamps, np.array([f['stamp'] for f in photos]), depth_K,
                      depth_size, voxel, max_depth)
    for o, k in zip(listed, kept):              # the replay shows the box once part of it was seen
        o['seen'] = round(float(np.percentile(seen[k['dots']], 20)), 4)
    LOG.info('Scene: %d walls, %d objects: %s', len(walls), len(listed),
             ', '.join(o['name'] for o in listed) or 'none')
    if measured:
        p = smooth(p, segment, voxel)
    return scene, segment, np.round(seen * 65535).astype(np.uint16), p, color


def run(bag: Path, model: Path, words: Optional[List[str]] = None, objects: bool = True,
        names: bool = True, every: int = 1, fit: bool = True):
    """Analyse the finished model in this folder; adds scene.json and points.bin to it.
    fit: the boxes to each other and to the walls, see arrange_model()."""
    t0 = time.time()
    meta = json.loads((model / 'meta.json').read_text())
    keep_previous(model)
    clear(model)                    # the dots as NVBLOX made them
    p, color = read_cloud(model / 'cloud.ply')
    rec = open_recording(bag, distances=distances_of(model))
    nodes, poses = built_path(rec, model)
    photos = posed_photos(rec, nodes, poses)
    if len(photos) != len(meta['path']):
        LOG.warning('The model was built from %d photos, the recording gives %d: is it the same?',
                    len(meta['path']), len(photos))
    steps = Steps(model.parent / 'steps')
    find = name = finder = namer = None
    if objects:
        try:
            from .objects import Finder, clean_words
            finder = Finder(clean_words(words) if words else None)

            def find(photo):
                image = rec.decode_photo(photo['jpeg'])
                found = finder(image)
                steps.photo(photo['number'], image, found)
                return found
        except (ImportError, OSError) as err:   # no internet on the first run, or an old image
            LOG.warning('No objects, only floor and walls: SAM 3 did not load. The first time it needs '
                        'internet and ./envrec.sh login; after an update ./envrec.sh setup. %s', err)
    if find and names and not words:            # words that were asked for stay as they are
        def name(views, guess):
            nonlocal namer, finder
            if namer is None:
                import torch
                from .names import Namer
                finder = None                   # both together are too much for 8 GB
                torch.cuda.empty_cache()
                namer = Namer()
            answer = namer([(rec.decode_photo(f['jpeg']), m) for f, m in views], guess)
            steps.name(guess, *answer)
            return answer

    def hidden(things, dots, use, look):
        nonlocal namer, finder
        import torch
        from . import boxer
        finder = namer = None                   # their memory is needed
        torch.cuda.empty_cache()
        try:
            LOG.info('== How large the objects are where no photo shows them (Boxer)')
            count = boxer.fill_in(things, kind, dots, use, rec.K, rec.size, look, rec.decode_photo, boxer.load())
            LOG.info('%d objects have hidden sides', count)
        except (ImportError, OSError, RuntimeError) as err:     # an old image, or no internet on the first run
            LOG.warning('The boxes end where the photos do: Boxer did not load. The first time it needs internet, '
                        'after an update ./envrec.sh setup. %s', err)
    info, parts = rec.depth_info, parts_of(rec) or [len(poses)]
    scene, segment, seen, new_p, new_color = analyse(
        p, photos, rec.K, rec.size, poses, np.array([n['stamp'] for n in nodes]),
        np.array(info.k, float).reshape(3, 3), (info.width, info.height), meta['voxel'],
        meta.get('max_depth', 4.0), find, name=name, every=every,
        max_photos=sum(max(200, OBJECT_PHOTOS * visited(poses[a:b])) for a, b in zip(
            np.cumsum([0, *parts]), np.cumsum(parts))),
        color=color / 255.0, depths=lambda use: Measured(rec, nodes, poses, use), hidden=find and hidden)
    if find:
        (model / 'cloud.ply').replace(model / MEASURED_CLOUD)
        write_cloud(model / 'cloud.ply', new_p.astype(np.float32), new_color)
        set_points(model, len(new_p))
    write_scene(model, scene, segment, seen)
    fitted = arrange_model(model, fit)
    # without lens distortion, like the outlines
    for k in sorted({view['photo'] for s in (scene, fitted) for o in s['objects'] for view in o['views']}):
        cv2.imwrite(str(model / f'photo_{k:04d}.jpg'), rec.decode_photo(photos[k]['jpeg'])[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    if len(photos) == len(meta['path']):    # a model of an older version has no photos of the path
        add_photos(model, rec, photos)
    LOG.info('Scene analysis: %.1f min', (time.time() - t0) / 60)


class Steps:
    """What the analysis finds on its way, for the GUI to show meanwhile: the photos, and per line of
    steps.jsonl the detections in a photo or the name given to an object."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        for old in [*folder.glob('photo_*.jpg'), *folder.glob('steps.jsonl')]:
            old.unlink()

    def write(self, line: Dict):
        with open(self.folder / 'steps.jsonl', 'a') as fh:
            fh.write(json.dumps(line) + '\n')

    def photo(self, number: int, image: np.ndarray, found: List[Dict]):
        cv2.imwrite(str(self.folder / f'photo_{number:04d}.jpg'), image[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.write({'photo': number, 'found': [
            {'label': d['label'], 'score': round(float(d['score']), 2), 'outline': outline(d['mask'])}
            for d in found]})

    def name(self, guess: List[str], word: str, piece: bool, sure: float):
        self.write({'guess': guess, 'name': word or None, 'piece': bool(piece),
                    'sure': round(float(sure), 2)})


def scene_files(model: Path) -> List[str]:
    """The files of the analysis to upload, scene.json last. Only photos of objects that are left."""
    if not (model / 'scene.json').exists() or not (model / 'points.bin').exists():
        return []
    objects = json.loads((model / 'scene.json').read_text())['objects']
    photos = {f'photo_{view["photo"]:04d}.jpg' for o in objects for view in o.get('views', ())}
    return ['points.bin', *sorted(f for f in photos if (model / f).exists()), 'scene.json']


def add_photos(model: Path, rec, photos: List[Dict]):
    """The photos along the camera path that are missing, for the replay."""
    write_photos(model, rec, photos)
    meta = json.loads((model / 'meta.json').read_text())
    (model / 'meta.json').write_text(json.dumps({**meta, 'photos': True}))


def set_points(model: Path, count: int):
    meta = json.loads((model / 'meta.json').read_text())
    (model / 'meta.json').write_text(json.dumps({**meta, 'points': count}))


def clear(model: Path):
    """Remove the analysis of this model, with the changes made to it. The photos stay: they are of the path."""
    if (model / MEASURED_CLOUD).exists():
        (model / MEASURED_CLOUD).replace(model / 'cloud.ply')
        set_points(model, len(read_cloud(model / 'cloud.ply')[0]))
    for file in [model / 'scene.json', model / 'points.bin', *(model / 'found').glob('*'), *(model / 'raw').glob('*')]:
        file.unlink(missing_ok=True)


def take_away(model: Path, to: Path):
    """Move the analysis of this model, with the changes made to it, into a folder of its own. What is left is
    the model as NVBLOX made it."""
    to.mkdir()
    scene, edits = json.loads((model / 'scene.json').read_text()), read_edits(model)
    (to / 'info.json').write_text(json.dumps({
        'time': (model / 'scene.json').stat().st_mtime, 'objects': len(scene['objects']),
        'changes': len(edits['names']) + len(edits['deleted'])}))
    if (model / MEASURED_CLOUD).exists():
        (model / 'cloud.ply').replace(to / 'cloud.ply')
        (model / MEASURED_CLOUD).replace(model / 'cloud.ply')
    for file in (model / 'found', model / 'raw', model.parent / 'steps', model / 'points.bin', model / 'scene.json'):
        if file.exists():
            file.replace(to / file.name)


def keep_previous(model: Path):
    """Before a new analysis: the one there is can be brought back with restore(). One that failed leaves
    nothing to keep, then the last good one stays."""
    if not (model / 'scene.json').exists() or not (model / 'points.bin').exists():
        return
    shutil.rmtree(model / 'taken', ignore_errors=True)
    take_away(model, model / 'taken')
    shutil.rmtree(model / PREVIOUS, ignore_errors=True)
    (model / 'taken').replace(model / PREVIOUS)


def restore(model: Path):
    """Swap the analysis with the one before it. Doing it again swaps them back."""
    previous, taken = model / PREVIOUS, model / 'taken'
    if not (previous / 'scene.json').exists():
        raise ValueError('There is no earlier result of this scan')
    shutil.rmtree(taken, ignore_errors=True)
    if (model / 'scene.json').exists() and (model / 'points.bin').exists():
        take_away(model, taken)
    clear(model)                                        # what one that failed may have left
    if (previous / 'cloud.ply').exists():
        (model / 'cloud.ply').replace(model / MEASURED_CLOUD)
        (previous / 'cloud.ply').replace(model / 'cloud.ply')
    for name, to in (('found', model), ('raw', model), ('steps', model.parent), ('points.bin', model),
                     ('scene.json', model)):            # scene.json last: then all is there
        if (previous / name).exists():
            if (to / name).is_dir():
                shutil.rmtree(to / name)
            (previous / name).replace(to / name)
    set_points(model, len(read_cloud(model / 'cloud.ply')[0]))
    for file in (model / 'cloud.ply', model / 'scene.json'):
        os.utime(file)                                  # new since the last upload
    shutil.rmtree(previous)
    if taken.exists():
        taken.replace(previous)


def previous_info(model: Path) -> Optional[Dict]:
    """When the analysis before this one was made, and how many objects and changes it has."""
    try:
        return json.loads((model / PREVIOUS / 'info.json').read_text())
    except (OSError, ValueError):
        return None


def forget_previous(model: Path):
    """After a new build: the analysis before it is of other dots."""
    shutil.rmtree(model / PREVIOUS, ignore_errors=True)


def arrange_model(model: Path, fit: bool = True) -> Dict:
    """Fit the boxes of a finished analysis together; without fit they are again as they were found. Always
    from what is kept in raw/, so it can be repeated. Changes made to the objects stay; those of an object
    that is not there now wait in raw/edits.json until it is again."""
    raw, found = model / 'raw', model / 'found'
    if not (raw / 'scene.json').exists():
        raw.mkdir(exist_ok=True)
        for name in ('points.bin', 'scene.json'):       # scene.json last: then both are there
            shutil.copy2((found if (found / name).exists() else model) / name, raw / name)
    before = json.loads((raw / 'scene.json').read_text())
    data = np.frombuffer((raw / 'points.bin').read_bytes(), '<u2')
    segment, seen = data[:len(data) // 2], data[len(data) // 2:]
    if fit:
        path = json.loads((model / 'meta.json').read_text())['path']
        p, color = read_cloud(model / 'cloud.ply')
        scene, segment = arrange(before, p, segment, np.array(path)[:, :3], color, seen / 65535.0)
    else:
        scene = {**before, 'arranged': False}
        LOG.info('The %d boxes and the walls are as they were found', len(scene['objects']))
    edits, left = read_edits(model), {o['segment'] for o in scene['objects']}
    if (raw / 'edits.json').exists():
        waiting = json.loads((raw / 'edits.json').read_text())
        edits = {'names': {**waiting['names'], **edits['names']},
                 'deleted': sorted({*waiting['deleted'], *edits['deleted']})}
    (raw / 'edits.json').write_text(json.dumps({
        'names': {k: v for k, v in edits['names'].items() if int(k) not in left},
        'deleted': [k for k in edits['deleted'] if k not in left]}))
    for file in found.glob('*'):
        file.unlink()
    write_scene(model, scene, segment, seen)
    names = {k: v for k, v in edits['names'].items() if int(k) in left}
    deleted = [k for k in edits['deleted'] if k in left]
    if names or deleted:
        edit(model, names, deleted)
    return scene


def read_edits(model: Path) -> Dict:
    file = model / 'found' / 'edits.json'
    return json.loads(file.read_text()) if file.exists() else {'names': {}, 'deleted': []}


def edit(model: Path, names: Dict[str, str], deleted: List[int]):
    """Rename and delete objects, given by their segment. Always counted from what the analysis found,
    which is kept in found/: nothing is lost, and an empty edit brings everything back."""
    found = model / 'found'
    found.mkdir(exist_ok=True)
    for name in ('points.bin', 'scene.json'):
        if not (found / name).exists():
            shutil.copy2(model / name, found / name)
    scene = json.loads((found / 'scene.json').read_text())
    known = {o['segment'] for o in scene['objects']}
    if not known.issuperset(deleted) or not known.issuperset(map(int, names)):
        raise ValueError('No such object: was the scan analysed again meanwhile?')
    scene['objects'] = [o for o in scene['objects'] if o['segment'] not in deleted]
    for o in scene['objects']:
        if str(o['segment']) in names:
            o['name'] = names[str(o['segment'])]
            o['label'] = re.sub(r'\s+\d+$', '', o['name']).lower()    # "Chair 2" is a chair
    data = np.frombuffer((found / 'points.bin').read_bytes(), '<u2').copy()
    segment = data[:len(data) // 2]             # a view: the dots of deleted objects are "other" now
    segment[np.isin(segment, deleted)] = OTHER
    for name, content in (('points.bin', data.tobytes()), ('scene.json', json.dumps(scene).encode()),
                          ('found/edits.json', json.dumps({'names': names, 'deleted': deleted}).encode())):
        part = model / (name + '.part')
        part.write_bytes(content)
        part.replace(model / name)


def write_scene(folder: Path, scene: Dict, segment: np.ndarray, seen: np.ndarray):
    (folder / 'points.bin').write_bytes(segment.astype('<u2').tobytes() + seen.astype('<u2').tobytes())
    (folder / 'scene.json').write_text(json.dumps(scene))
