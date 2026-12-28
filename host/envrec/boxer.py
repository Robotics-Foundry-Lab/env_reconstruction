"""How large a thing really is: Boxer guesses the sides of it that the camera never saw.

The box around the dots of an object ends where the camera's view ended: of a cupboard seen only from the
front there is only the front. Boxer (Meta, BOXER License) was trained on many rooms and gives, for an
outline in a photo and the depth around it, the whole box."""

import logging
import os
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from .geometry import invert

LOG = logging.getLogger('envrec.boxer')
CODE = os.environ.get('BOXER_CODE', '/opt/boxer')       # see Dockerfile
MODEL, VERSION = 'facebook/boxer', 'bbe46a3b8546526410827f01b4e6b2e73820a6b2'
NET = 'boxernet_hw960in2x6d768-c88128f8.ckpt'
EYES = 'dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth'


class Boxer:
    def __init__(self, weights: Path):
        if CODE not in sys.path:
            sys.path.append(CODE)
        from boxernet import dinov3_wrapper
        dinov3_wrapper.CKPT_PATH = str(weights)
        from boxernet.boxernet import BoxerNet
        from utils.tw.camera import CameraTW
        from utils.tw.pose import PoseTW
        self.Camera, self.Pose = CameraTW, PoseTW
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.net = BoxerNet.load_from_checkpoint(str(weights / NET), device=self.device)

    def __call__(self, image: np.ndarray, K: np.ndarray, T: np.ndarray, points: np.ndarray,
                 boxes: np.ndarray) -> List[Dict]:
        """image: RGB. T: camera in the map, whose z is up. points [n, 3]: measured there. boxes [m, 4]: x0 y0
        x1 y1 in the image. Returns per box the center, size, yaw and how sure it is."""
        n, (h, w) = int(self.net.hw), image.shape[:2]
        x, y = n / w, n / h
        camera = torch.tensor([n, n, K[0, 0] * x, K[1, 1] * y, K[0, 2] * x, K[1, 2] * y, -1, 1e-3, n, n,
                               1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32)
        eye = T[:3, 3]                          # the origin, so that small numbers are exact
        small = cv2.resize(image, (n, n), interpolation=cv2.INTER_LINEAR)
        datum = {
            'img0': torch.from_numpy(small).permute(2, 0, 1)[None].float() / 255,
            'cam0': self.Camera(camera),
            'T_world_rig0': self.Pose(torch.from_numpy(np.r_[T[:3, :3].ravel(), 0, 0, 0]).float()),
            'sdp_w': torch.from_numpy(points - eye).float(),
            'bb2d': torch.from_numpy(np.c_[boxes[:, [0, 2]] * x, boxes[:, [1, 3]] * y]).float()}
        kind = torch.bfloat16 if self.device == 'cuda' else torch.float32
        with torch.autocast(self.device, dtype=kind, enabled=self.device == 'cuda'):
            found = self.net(datum)['obbs_pr_w'][0].float().cpu()
        corners, sure = found.bb3corners_world.numpy(), found.prob.reshape(-1).numpy()
        out = []
        for c, s in zip(corners, sure):
            low = c[np.argsort(c[:, 2])[:4], :2]                    # an upright box: its foot
            (_, (a, b), turn) = cv2.minAreaRect(low.astype(np.float32))
            z = c[:, 2].min(), c[:, 2].max()
            out.append({'center': [*(low.mean(0) + eye[:2]), sum(z) / 2 + eye[2]],
                        'size': [a, b, z[1] - z[0]], 'yaw': float(np.radians(turn)), 'sure': float(s)})
        return out


def load() -> Boxer:
    if not (Path(CODE) / 'boxernet').is_dir():
        raise ImportError(f'{CODE} is missing')
    from .models import one_file
    one_file(MODEL, VERSION, EYES)
    return Boxer(Path(one_file(MODEL, VERSION, NET)).parent)


# Which things Boxer may make larger: solid ones. What is flat, soft or a person ends where it was seen
SOLID = {'cabinet', 'wardrobe', 'refrigerator', 'chest of drawers', 'nightstand', 'sideboard', 'oven', 'dishwasher',
         'washing machine', 'shelf', 'bookshelf', 'desk', 'table', 'coffee table', 'sofa', 'bed', 'pet bed', 'chair',
         'office chair', 'armchair', 'stool', 'footstool', 'bench', 'storage box', 'cardboard box', 'box', 'basket',
         'crate', 'trash bin', 'suitcase', 'speaker', 'printer', 'safe', 'toaster', 'microwave', 'toilet', 'bathtub',
         'sink', 'drawer', 'tv stand', 'laundry basket', 'aquarium'}
SURE = 0.4          # of Boxer, less is a guess
FITS = 0.85         # so many of the dots of a thing must be in Boxer's box ...
SLACK = 0.06        # m, which may be so much too small,
LOOSE = 0.05        # and so much more per m of its size: the guess for a bed is less exact than for a stool
TURNED = np.radians(20)     # and it must not be turned more against the measured box
FRONT = 0.10        # m, the front of a piece is that of the thing if it is so near
MANY = 4            # photos that agree are enough, no matter how many show something else
LEAST = 0.05        # m, less is not worth a change
MOST = 1.0          # m, a side moves at most so far, and at most as far as the thing is long now,
SURELY = 8          # unless so many photos agree. Then at most ...
BED = 2.2           # m
REACH = 0.4         # of the guesses may say less: the others all agree that it goes on so far
STEP = 0.04         # m, the space beside a thing is checked in such slices
THROUGH = 0.25      # of a slice was looked through: it is empty
TAKEN = 0.25        # of a slice has dots of something else


def axes(yaw: float) -> np.ndarray:
    return np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])


def beyond(box: Dict, guess: Dict, q: np.ndarray):
    """How far Boxer's box reaches past the sides of the measured one: -x, x, -y, y. NaN where it can't tell:
    the outline in a photo is often only of a piece, but if that starts at the same front, it says how deep the
    thing is. None if it is somewhere else. q: the dots of the thing."""
    if guess['sure'] < SURE:
        return None
    turn = (guess['yaw'] - box['yaw'] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if abs(turn) > TURNED:
        return None
    # its sides as those of the measured box: they are nearly parallel
    half, own = np.array(guess['size']) / 2, np.array(box['size']) / 2
    swap = int(abs(axes(guess['yaw'])[0] @ axes(box['yaw'])[0]) < 0.7)
    wide = half[[swap, 1 - swap, 2]]
    mid = np.r_[axes(box['yaw']) @ (np.array(guess['center'][:2]) - box['center'][:2]),
                guess['center'][2] - box['center'][2]]
    low, high = -(mid - wide) - own, mid + wide - own
    sides = np.array([low[0], high[0], low[1], high[1]])
    at = np.c_[(q[:, :2] - guess['center'][:2]) @ axes(guess['yaw']).T, q[:, 2] - guess['center'][2]]
    if np.all(np.abs(at) < half + SLACK + LOOSE * max(guess['size']), axis=1).mean() >= FITS:
        return sides
    inside = np.abs(mid) < own + SLACK
    opposite = np.array([high[0], low[0], high[1], low[1]])
    known = np.array([inside[[j for j in range(3) if j != k]].all() for k in (0, 0, 1, 1)]) \
        & (np.abs(opposite) < FRONT)
    return np.where(known, sides, np.nan) if known.any() else None


def slices(box: Dict, side: int, far: float):
    """Points in the space beside one side of a box, slice by slice from the box on."""
    own, k, sign = np.array(box['size'], float) / 2, side // 2, (-1, 1)[side % 2]
    others = [j for j in range(3) if j != k]
    grids = [np.linspace(-0.85, 0.85, int(np.clip(2 * own[j] / STEP, 3, 14))) * own[j] for j in others]
    a, b = [g.ravel() for g in np.meshgrid(*grids)]
    for away in np.arange(STEP / 2, far, STEP):
        at = np.zeros((len(a), 3))
        at[:, others[0]], at[:, others[1]], at[:, k] = a, b, sign * (own[k] + away)
        yield away, np.c_[at[:, :2] @ axes(box['yaw']) + box['center'][:2], at[:, 2] + box['center'][2]]


def hidden(box: Dict, side: int, far: float, seen, near) -> float:
    """How far a side may move: until space that the camera looked through, or where another solid thing is.
    seen: points -> (looked through?, known at all?) near: points -> is a dot of something else there?"""
    free = 0.0
    for away, q in slices(box, side, far):
        if seen(q).mean() > THROUGH or near(q).mean() > TAKEN:
            return free
        free = away + STEP / 2
    return min(free, far)


def whole(box: Dict, guesses: List[Dict], q: np.ndarray, seen, near):
    """The measured box with the sides that were hidden where Boxer puts them, or None. Not its top: the robot is
    low and sees the upper edge of all that is higher."""
    looks = [beyond(box, g, q) for g in guesses]
    votes = np.array([x for x in looks if x is not None]).reshape(-1, 4)
    if len(votes) < 2 or len(votes) < MANY and len(votes) < sum(x is None for x in looks) / 2:
        return None
    more = np.zeros(4)
    for side in range(4):
        mine = votes[~np.isnan(votes[:, side]), side]
        if len(mine) >= 2:
            far = np.quantile(mine, REACH, method='lower')
            most = BED if (mine >= far).sum() >= SURELY else min(MOST, max(box['size']))
            if far >= LEAST:
                more[side] = min(far, most)
    for side in np.nonzero(more)[0]:
        more[side] = hidden(box, side, more[side], seen, near)
    more[more < LEAST] = 0
    if not more.any():
        return None
    move = np.array([more[1] - more[0], more[3] - more[2]]) / 2
    return {'center': [*(np.array(box['center'][:2]) + move @ axes(box['yaw'])), box['center'][2]],
            'size': (np.array(box['size']) + [more[0] + more[1], more[2] + more[3], 0]).tolist(),
            'yaw': box['yaw'], 'photos': len(votes), 'more': more}


class Space:
    """What the photos looked through: how far away the surface is that each of them shows."""

    GRID = 8            # pixels

    def __init__(self, K: np.ndarray, size):
        self.K, self.size, self.looks = K, size, []

    def add(self, T: np.ndarray, u: np.ndarray, v: np.ndarray, z: np.ndarray):
        """A camera and the dots it sees."""
        w, h = self.size
        front = np.full((h // self.GRID + 1, w // self.GRID + 1), np.inf, np.float32)
        np.minimum.at(front, ((v / self.GRID).astype(int), (u / self.GRID).astype(int)), z)
        front[np.isinf(front)] = 0
        # the nearest around, so that nothing is empty just because it is beside an edge
        near = np.where(front > 0, front, np.inf)
        near = cv2.erode(near, np.ones((3, 3), np.uint8))
        self.looks.append((invert(T), np.where(front > 0, near, 0)))

    def through(self, q: np.ndarray) -> np.ndarray:
        """Which of the points did a photo look through?"""
        out = np.zeros(len(q), bool)
        for W, front in self.looks:
            c = q @ W[:3, :3].T + W[:3, 3]
            z = np.maximum(c[:, 2], 1e-3)
            u = (c[:, 0] / z * self.K[0, 0] + self.K[0, 2]) / self.GRID
            v = (c[:, 1] / z * self.K[1, 1] + self.K[1, 2]) / self.GRID
            ok = (c[:, 2] > 0.15) & (u >= 0) & (v >= 0) & (u < front.shape[1]) & (v < front.shape[0])
            there = np.zeros(len(q))
            there[ok] = front[v[ok].astype(int), u[ok].astype(int)]
            out |= there > z + 0.06 + 0.02 * z
        return out


def fill_in(objects: List[Dict], kind: Callable[[str], str], p: np.ndarray, photos: List[Dict], K: np.ndarray, size,
            look: Callable, decode: Callable, boxer: Callable) -> int:
    """Gives the objects whose hidden sides Boxer can tell a 'whole': the box with them. objects: with box, 'label',
    'dots' and the 'found' [(photo, x0 y0 x1 y1)] of each. look: photo number -> the dots it sees, see scene.View.
    boxer: a Boxer. Returns how many got one."""
    solid = [o for o in objects if kind(o['label']) in SOLID and len({k for k, _ in o['found']}) >= 2]
    wanted: Dict[int, List] = {}
    for n, o in enumerate(solid):
        for k, box in o['found']:
            wanted.setdefault(k, []).append((n, box))
    guesses: List[List[Dict]] = [[] for _ in solid]
    space, last = Space(K, size), time.time()
    for done, (k, finds) in enumerate(sorted(wanted.items())):
        if time.time() - last > 10:
            last = time.time()
            LOG.info('  hidden sides: photo %d of %d', done + 1, len(wanted))
        view = look(k)
        space.add(photos[k]['T'], view.u, view.v, view.z)
        if len(view.index) < 100:
            continue
        found = boxer(decode(photos[k]['jpeg']), K, photos[k]['T'], p[view.index], np.array([b for _, b in finds], float))
        for (n, _), guess in zip(finds, found):
            guesses[n].append(guess)
    count = 0
    for o, mine in zip(solid, guesses):
        # not what lies on it or is part of it without a name, like the pillows on a bed: only other solid things
        rest = np.zeros(len(p), bool)
        for other in solid:
            rest[other['dots']] = True
        rest[o['dots']] = False
        far = np.linalg.norm(np.array(o['size']) / 2) + BED + 0.1
        i = np.nonzero(rest & np.all(np.abs(p - o['center']) < far, axis=1))[0]
        tree = cKDTree(p[i]) if len(i) else None

        def near(q):
            return tree.query(q, distance_upper_bound=0.03)[0] < 0.03 if tree else np.zeros(len(q), bool)
        out = whole(o, mine, p[o['dots']], space.through, near)
        if out:
            o['whole'] = {k: out[k] for k in ('center', 'size', 'yaw', 'photos')}
            count += 1
    return count
