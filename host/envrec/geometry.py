"""Poses, quaternions, a TF buffer for recorded /tf and /tf_static, and similarity alignment.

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


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """x y z w, w >= 0."""
    m = r
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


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

    def to_root(self, frame: str, stamp: float, tolerance: float) -> Optional[Tuple[str, np.ndarray]]:
        if not self._sorted:
            self._sort()
        T = np.eye(4)
        for _ in range(64):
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
        a = self.to_root(source, stamp, tolerance)
        b = self.to_root(target, stamp, tolerance)
        if a is None or b is None or a[0] != b[0]:
            return None
        return invert(b[1]) @ a[1]


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """s, R, t minimising |dst - (s R src + t)|^2 for point sets [N,3]."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var) if with_scale and var > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def robust_sim3(src: np.ndarray, dst: np.ndarray, threshold: float, iterations: int = 2000,
                seed: int = 0):
    """RANSAC around umeyama: robot poses have outliers (VSLAM jumps, wheel slip).
    Returns (s, R, t, inlier mask) or None."""
    n = len(src)
    if n < 3:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        idx = rng.choice(n, 3, replace=False)
        if np.linalg.matrix_rank(src[idx] - src[idx].mean(0), tol=1e-6) < 2:
            continue
        s, R, t = umeyama(src[idx], dst[idx])
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        inliers = err < threshold
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 3:
        return None
    # refine on all inliers, twice
    for _ in range(2):
        s, R, t = umeyama(src[best], dst[best])
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        best = err < threshold
    return s, R, t, best
