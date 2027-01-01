"""Poses, quaternions, a TF buffer for recorded /tf and /tf_static.

Conventions: 4x4 homogeneous matrices T_a_b map points from frame b to frame a. Quaternions are
x y z w like ROS. Cameras use the OpenCV optical frame (x right, y down, z forward), which is
what the RealSense *_optical_frame is.
"""

import bisect
from typing import Dict, List, Optional, Tuple

import numpy as np


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def make_pose(t, q) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(q)
    T[:3, 3] = t
    return T


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(d)
    return (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / np.sin(theta)


def rotation_angle(R: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


class TfBuffer:
    """All transforms of a recording. Each child frame has one parent (a TF tree)."""

    def __init__(self):
        self.static: Dict[str, Tuple[str, np.ndarray]] = {}   # child -> (parent, T_parent_child)
        self.dynamic: Dict[str, Tuple[str, List[float], List[np.ndarray], List[np.ndarray]]] = {}
        self._sorted = True

    def add(self, msg, static: bool):
        for tf in msg.transforms:
            child = tf.child_frame_id.lstrip('/')
            parent = tf.header.frame_id.lstrip('/')
            tr, rot = tf.transform.translation, tf.transform.rotation
            t = np.array([tr.x, tr.y, tr.z])
            q = np.array([rot.x, rot.y, rot.z, rot.w])
            if static:
                self.static[child] = (parent, make_pose(t, q))
            else:
                stamp = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
                entry = self.dynamic.setdefault(child, (parent, [], [], []))
                entry[1].append(stamp)
                entry[2].append(t)
                entry[3].append(q / np.linalg.norm(q))
                self._sorted = False

    def _sort(self):
        for child, (parent, times, ts, qs) in list(self.dynamic.items()):
            order = np.argsort(times, kind='stable')
            self.dynamic[child] = (parent, [times[i] for i in order], [ts[i] for i in order],
                                   [qs[i] for i in order])
        self._sorted = True

    def frames(self) -> List[str]:
        names = set(self.static) | set(self.dynamic)
        names |= {p for p, _ in self.static.values()} | {v[0] for v in self.dynamic.values()}
        return sorted(names)

    def _edge(self, child: str, stamp: float, tolerance: float) -> Optional[Tuple[str, np.ndarray]]:
        if child in self.static:
            return self.static[child]
        if child not in self.dynamic:
            return None
        parent, times, ts, qs = self.dynamic[child]
        i = bisect.bisect_left(times, stamp)
        if i == 0:
            return (parent, make_pose(ts[0], qs[0])) if times[0] - stamp <= tolerance else None
        if i == len(times):
            return (parent, make_pose(ts[-1], qs[-1])) if stamp - times[-1] <= tolerance else None
        t0, t1 = times[i - 1], times[i]
        if t1 - t0 > 2 * tolerance + 1.0:
            # a gap in the TF stream (e.g. a restarted node): only near one of the samples
            if stamp - t0 <= tolerance:
                return parent, make_pose(ts[i - 1], qs[i - 1])
            if t1 - stamp <= tolerance:
                return parent, make_pose(ts[i], qs[i])
            return None
        a = (stamp - t0) / (t1 - t0) if t1 > t0 else 0.0
        return parent, make_pose(ts[i - 1] + a * (ts[i] - ts[i - 1]), slerp(qs[i - 1], qs[i], a))

    def nearest(self, child: str, parent: str, stamp: float) -> Optional[np.ndarray]:
        """The measured transform that is closest in time, however long ago."""
        if not self._sorted:
            self._sort()
        if child not in self.dynamic or self.dynamic[child][0] != parent:
            return None
        _, times, ts, qs = self.dynamic[child]
        i = bisect.bisect_left(times, stamp)
        if i == len(times) or i and stamp - times[i - 1] < times[i] - stamp:
            i -= 1
        return make_pose(ts[i], qs[i])

    def to_root(self, frame: str, stamp: float, tolerance: float,
                until: str = None) -> Optional[Tuple[str, np.ndarray]]:
        if not self._sorted:
            self._sort()
        T = np.eye(4)
        for _ in range(64):
            if frame == until:
                return frame, T
            edge = self._edge(frame, stamp, tolerance)
            if edge is None:
                # a frame without parent is the root; a missing dynamic transform is a failure
                return (frame, T) if frame not in self.dynamic else None
            frame, T_parent = edge[0], edge[1] @ T
            T = T_parent
        raise RuntimeError('TF loop')

    def lookup(self, target: str, source: str, stamp: float,
               tolerance: float = 0.15) -> Optional[np.ndarray]:
        """T_target_source at stamp, or None."""
        # straight up the tree: what is above the target may be missing at that time
        a = self.to_root(source, stamp, tolerance, target)
        if a is not None and a[0] == target:
            return a[1]
        b = self.to_root(target, stamp, tolerance)
        if a is None or b is None or a[0] != b[0]:
            return None
        return invert(b[1]) @ a[1]


class Near:
    """Finds the points around a camera without looking at all of them: a building has many millions."""

    def __init__(self, p: np.ndarray, cell: float = 2.0):
        self.cell = cell
        at = np.floor(p[:, :2] / cell).astype(np.int64)
        self.order = np.lexsort(at.T)
        at = at[self.order]
        first = np.r_[True, np.any(np.diff(at, axis=0) != 0, axis=1)] if len(at) else np.zeros(0, bool)
        start = np.nonzero(first)[0]
        self.cells = at[start]
        self.spans = np.stack([start, np.r_[start[1:], len(at)]], 1)

    def __call__(self, eye: np.ndarray, reach: float) -> np.ndarray:
        """Sorted numbers of all points up to reach away from the eye (and some more)."""
        lo, hi = np.floor((eye[:2] - reach) / self.cell), np.floor((eye[:2] + reach) / self.cell)
        ok = np.all((self.cells >= lo) & (self.cells <= hi), axis=1)
        if not ok.any():
            return np.zeros(0, np.int64)
        return np.sort(np.concatenate([self.order[a:b] for a, b in self.spans[ok]]))


def visited(poses: np.ndarray) -> int:
    """Size of the area the camera was in: number of 2 m x 2 m squares."""
    return len(np.unique(np.floor(np.asarray(poses)[:, :2, 3] / 2.0).astype(int), axis=0))
