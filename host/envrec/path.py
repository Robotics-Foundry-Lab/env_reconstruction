"""One smooth camera path for the whole recording.

The live map -> odom correction jumps whenever the robot's SLAM closes a loop, and what was
recorded before the jump keeps its old, wrong pose. The recorder therefore stores where the SLAM
(slam_toolbox) puts all its earlier scans after each correction. Here they are joined by the
odometry, which drifts but never jumps, in a pose graph: a path without jumps that closes its loops.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .bagdata import Recording, open_bag
from .geometry import invert

LOG = logging.getLogger('envrec.path')
SLAM_TOPIC = '/env_reconstruction/slam_trajectory'


def _log(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_rotvec()], 1)


def _inv(T: np.ndarray) -> np.ndarray:
    out = np.tile(np.eye(4), (len(T), 1, 1))
    out[:, :3, :3] = T[:, :3, :3].transpose(0, 2, 1)
    out[:, :3, 3] = -np.einsum('nij,nj->ni', out[:, :3, :3], T[:, :3, 3])
    return out


def errors(T: np.ndarray, i, j, Zi: np.ndarray):
    """How far T_i_j is from the measured Z (Zi: its inverse), [m,6] in m and rad, and how that changes
    when pose i and pose j move in their own frame."""
    m = len(i)
    E = Zi @ _inv(T[i]) @ T[j]
    A = _inv(T[j]) @ T[i]                                     # adjoint: motion of i seen from j
    R, t = A[:, :3, :3], A[:, :3, 3]
    S = np.zeros((m, 3, 3))
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -t[:, 2], t[:, 1], -t[:, 0]
    S -= S.transpose(0, 2, 1)
    Ad = np.zeros((m, 6, 6))
    Ad[:, :3, :3], Ad[:, 3:, 3:], Ad[:, :3, 3:] = R, R, S @ R
    Jj = np.zeros((m, 6, 6))
    Jj[:, :3, :3], Jj[:, 3:, 3:] = E[:, :3, :3], np.eye(3)    # translation error is in Z's frame
    return _log(E), -Jj @ Ad, Jj


def moved_by(T: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Poses after a small motion x [n,6] in their own frame."""
    T = T.copy()
    T[:, :3, 3] += np.einsum('nij,nj->ni', T[:, :3, :3], x[:, :3])
    T[:, :3, :3] = T[:, :3, :3] @ Rotation.from_rotvec(x[:, 3:]).as_matrix()
    return T


def solve_graph(T: np.ndarray, i, j, Z, sigma, iterations: int = 20):
    """Pose graph. Z[k] is the measured T_i_j, sigma [k,2] its error in m and rad."""
    n, m = len(T), len(i)
    Zi = _inv(Z)
    W = np.repeat(1 / sigma, 3, axis=1)
    row = np.arange(6 * m).reshape(m, 6)
    rows = np.broadcast_to(row[:, :, None], (m, 6, 6))
    ci = np.broadcast_to((6 * i[:, None] + np.arange(6))[:, None], (m, 6, 6))
    cj = np.broadcast_to((6 * j[:, None] + np.arange(6))[:, None], (m, 6, 6))
    for _ in range(iterations):
        r, Ji, Jj = errors(T, i, j, Zi)
        r, Ji, Jj = r * W, Ji * W[:, :, None], Jj * W[:, :, None]
        J = sparse.csr_matrix((np.r_[Ji.ravel(), Jj.ravel()],
                               (np.r_[rows.ravel(), rows.ravel()], np.r_[ci.ravel(), cj.ravel()])),
                              shape=(6 * m, 6 * n))
        H = J.T @ J + sparse.diags(np.r_[np.full(6, 1e8), np.full(6 * n - 6, 1e-6)])
        x = -spsolve(H.tocsc(), J.T @ r.ravel()).reshape(n, 6)
        T = moved_by(T, x)
        if np.abs(x).max() < 1e-5:
            break
    return T


def pair_scans(xy: np.ndarray, live: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The place of each scan in the graph of the SLAM, and its time and live pose. If the recording started later
    than the SLAM, the first ones have no time, and the last may be missing in either list. Loops move only
    some of the scans, so with the right partner most are where they were."""
    n, m = len(xy), len(live)
    best = None
    for late in sorted(range(-(m - 10), n - 10 + 1), key=lambda s: abs(s - (n - m))):   # live[i] is xy[i + late]
        a, b = max(0, late), min(n, m + late)
        if b - a < 0.8 * min(n, m):
            continue
        off = np.linalg.norm(xy[a:b] - live[a - late:b - late, 1:3], axis=1)
        # many loops: their neighbours still follow each other in the same steps
        step = np.linalg.norm(np.diff(xy[a:b], axis=0) - np.diff(live[a - late:b - late, 1:3], axis=0), axis=1)
        cost = np.median(off) + np.median(step)
        if best is None or cost < best[0] - 0.01:
            best = cost, a, b, late
    _, a, b, late = best
    if late != n - m:
        LOG.info('The last %s of the SLAM is missing in the recording', 'place' if late > n - m else 'scan')
    return xy[a:b], live[a - late:b - late]


def smooth_path(rec: Recording, nodes: List[Dict]) -> Optional[np.ndarray]:
    """Poses of the nodes on the path of the robot's own SLAM, with every loop closure applied to
    the past. None if the recording doesn't have it.

    slam_toolbox gives the corrected x, y of all its scans, but not their heading and time. The time
    comes from its /pose message per scan (same order), the heading from the odometry between the
    scans, fitted to the corrected positions."""
    last = None
    with open_bag(rec.bag) as reader:
        conns = [c for c in reader.connections if c.topic == SLAM_TOPIC]
        # an empty list would mean all topics
        for conn, _t, raw in reader.messages(connections=conns) if conns else ():
            last = reader.deserialize(raw, conn.msgtype).data
    if last is None:
        return None
    data = json.loads(last)
    graph, scans = sorted(data['nodes']), sorted(data['scans'])
    if min(len(graph), len(scans)) < 10:
        LOG.warning('The recorded SLAM trajectory has only %d scans', min(len(graph), len(scans)))
        return None
    xy, live = pair_scans(np.array(graph)[:, 1:], np.array(scans))
    base = 'base_footprint' if 'base_footprint' in rec.tf.frames() else 'base_link'
    odom = [rec.tf.lookup('odom', base, t) for t in live[:, 0]]
    use = [i for i, T in enumerate(odom) if T is not None]
    xy, live, odom = xy[use], live[use], np.array([odom[i] for i in use])
    n = len(odom)
    T = np.tile(np.eye(4), (n + 1, 1, 1))  # node 0 is the map origin
    T[1:, :3, :3] = Rotation.from_euler('z', live[:, 3:4]).as_matrix()
    T[1:, :2, 3] = xy
    step = _inv(odom[:-1]) @ odom[1:]
    dist = np.linalg.norm(step[:, :3, 3], axis=1)
    turn = np.linalg.norm(Rotation.from_matrix(step[:, :3, :3]).as_rotvec(), axis=1)
    fix = np.tile(np.eye(4), (n, 1, 1))
    fix[:, :2, 3] = xy
    fix[:, :3, :3] = T[1:, :3, :3]
    # The live heading is right unless a loop closure turned the scan afterwards. A turn also moves
    # the scans around it: by 1 cm per 0.01 rad at 1 m. So look at all scans within 1 m of path.
    moved = np.linalg.norm(xy - live[:, 1:3], axis=1)
    path = np.r_[0, np.cumsum(dist)]
    lo, hi = np.searchsorted(path, path - 1.0), np.searchsorted(path, path + 1.0, 'right')
    near = np.array([moved[a:b].max() for a, b in zip(lo, hi)])
    sigma = np.concatenate([np.stack([0.003 + 0.05 * dist, 0.002 + 0.04 * turn], 1),
                            np.stack([np.full(n, 0.005), 0.01 + near], 1)])
    T = solve_graph(T, np.r_[np.arange(1, n), np.zeros(n, int)],
                       np.r_[np.arange(2, n + 1), np.arange(1, n + 1)],
                       np.concatenate([step, fix]), sigma)
    T = T[1:]
    moved = np.linalg.norm(T[:, :2, 3] - live[:, 1:3], axis=1)
    LOG.info("Path of the robot's SLAM: %d scans, loop closures moved them by %.1f cm (median), "
             '%.1f cm (max)', n, 100 * np.median(moved), 100 * moved.max())
    # map -> odom correction at every scan, blended in between
    C = T @ _inv(odom)
    out = []
    for node in nodes:
        t = node['stamp']
        if t > live[-1, 0]:  # after the last stored scan nothing was corrected any more
            out.append(node['live'])
            continue
        j = int(np.clip(np.searchsorted(live[:, 0], t), 1, n - 1))
        a = np.clip((t - live[j - 1, 0]) / max(live[j, 0] - live[j - 1, 0], 1e-6), 0, 1)
        P = C[j - 1:j + 1] @ node['odom']  # blended at the camera, not at the far odom origin
        M = np.eye(4)
        M[:3, 3] = (1 - a) * P[0, :3, 3] + a * P[1, :3, 3]
        M[:3, :3] = Rotation.from_matrix(P[:, :3, :3]).mean([1 - a + 1e-9, a + 1e-9]).as_matrix()
        out.append(M)
    return np.array(out)


def camera_path(rec: Recording) -> Tuple[List[Dict], np.ndarray, bool]:
    """Depth images, the pose of each, and whether the loops are closed in these poses."""
    if hasattr(rec, 'parts'):       # merged: solved together already, see merge.py
        return rec.camera_path()
    nodes = rec.nodes()
    if len(nodes) < 10:
        raise RuntimeError('Almost no depth image has a pose in TF: was Navigation running?')
    poses = smooth_path(rec, nodes)
    if poses is not None:
        return nodes, poses, True
    LOG.warning('This recording has no SLAM trajectory (Lidar SLAM off, or an old recorder): '
                'using the live path, which jumps when a loop closes')
    return nodes, np.array([n['live'] for n in nodes]), False


def built_path(rec: Recording, model: Path) -> Tuple[List[Dict], np.ndarray]:
    """Depth images and their poses as this model was built with them."""
    nodes, poses, _ = camera_path(rec)
    file, camera = model / 'trajectory.json', model / 'camera.json'
    if file.exists():
        built = {x['stamp']: x['T_map_depth'] for x in json.loads(file.read_text())}
        # not a new choice: another version may have left out some at the start, which changes all after it
        mine = nodes if hasattr(rec, 'parts') else rec.nodes(only=built)
        if len(mine) == len(built) and all(n['stamp'] in built for n in mine):
            nodes = mine
            poses = np.array([built[n['stamp']] for n in nodes])
            if camera.exists():
                rec.depth_error = json.loads(camera.read_text())['depth_error']
    return nodes, poses


def save_path(file: Path, nodes: List[Dict], poses: np.ndarray, loops: bool, parts: List[int] = None):
    """The camera's way as the GUI shows it: by odometry alone, live with its jumps, and corrected.
    parts: how many of the nodes each recording has, if several are merged."""
    if parts and len(parts) > 1:
        ways, k = [], 0
        for n in parts:
            save_path(file, nodes[k:k + n], poses[k:k + n], loops)
            ways.append(json.loads(file.read_text()))
            k += n
        moved = [w['moved'] for w in ways]
        file.write_text(json.dumps({
            'loops': loops, 'parts': parts, 'length': round(sum(w['length'] for w in ways), 2),
            'seconds': round(sum(w['seconds'] for w in ways), 1),
            'jumps': sum(w['jumps'] for w in ways),
            'moved': {'median': float(np.median([m['median'] for m in moved])),
                      'max': max(m['max'] for m in moved)},
            **{kind: sum((w[kind] for w in ways), []) for kind in ('odom', 'live', 'smooth')}}))
        return
    odom, live = np.array([n['odom'] for n in nodes]), np.array([n['live'] for n in nodes])
    shift = live @ _inv(odom)                   # map -> odom: changes whenever the SLAM corrects
    here = np.einsum('nij,nj->ni', shift[1:], odom[1:, :, 3]) - np.einsum(
        'nij,nj->ni', shift[:-1], odom[1:, :, 3])
    way = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    moved = np.linalg.norm(poses[:, :3, 3] - live[:, :3, 3], axis=1)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({
        'loops': loops, 'length': round(float(way.sum()), 2),
        'seconds': round(nodes[-1]['stamp'] - nodes[0]['stamp'], 1),
        'jumps': int((np.linalg.norm(here, axis=1) > 0.02).sum()),
        'moved': {'median': round(float(np.median(moved)), 4), 'max': round(float(moved.max()), 4)},
        'odom': np.round((shift[0] @ odom)[:, :3, 3], 3).tolist(),
        'live': np.round(live[:, :3, 3], 3).tolist(),
        'smooth': np.round(poses[:, :3, 3], 3).tolist()}))


def parts_of(rec) -> List[int]:
    """How many depth images each of the merged recordings has."""
    return [len(stamps) for stamps, _ in getattr(rec, 'solved', ())]


def posed_photos(rec: Recording, nodes: List[Dict], poses: np.ndarray) -> List[Dict]:
    """The chosen photos with their pose T on the smooth path."""
    if hasattr(rec, 'parts'):
        return rec.posed_photos(nodes, poses)
    stamps = np.array([n['stamp'] for n in nodes])
    photos = rec.photos()
    for f in photos:
        i = int(np.abs(stamps - f['stamp']).argmin())
        T = rec.tf.lookup('odom', rec.color_frame, f['stamp'])
        f['T'] = None if T is None else poses[i] @ invert(nodes[i]['odom']) @ T
    return [f for f in photos if f['T'] is not None]
