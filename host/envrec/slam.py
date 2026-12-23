"""Offline SLAM: one consistent camera path for the whole recording.

The live map -> odom correction jumps whenever the robot's SLAM closes a loop, and what was
recorded before the jump keeps its old, wrong pose. Here the whole path is solved at once:

  * backbone: the smooth odometry (odom frame), which drifts but never jumps
  * loop closures: photos of the same place at different times (SIFT), with the depth image giving
    the distances, so each match is a full metric pose between both cameras (PnP)
  * a pose graph spreads every correction over the path before and after it; wrong matches lose
    their influence (Geman-McClure weights)
"""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from typing import Dict, List

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
import torch

from .bagdata import COLOR_TOPIC, MIN_GAP, Extractor, open_bag, register_depth, sharpness, stamp_of
from .geometry import invert, rotation_angle, umeyama

LOG = logging.getLogger('envrec.slam')
SLAM_TOPIC = '/env_reconstruction/slam_trajectory'


def load(ex: Extractor) -> List[Dict]:
    """One node per depth image: depth, the sharpest photo within 0.1 s, odometry and live pose."""
    ex.undistortion()
    nodes = []
    with open_bag(ex.bag) as reader:
        conns = [c for c in reader.connections if c.topic == ex.depth_topic]
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t, frame = stamp_of(msg), msg.header.frame_id
            if nodes and 0 <= t - nodes[-1]['stamp'] < MIN_GAP:
                continue
            odom, live = ex.tf.lookup('odom', frame, t), ex.camera_pose(frame, t)
            depth = ex.decode_depth(msg)
            if odom is None or live is None or depth is None:
                continue
            a, b = ex.tf.lookup('odom', frame, t - 0.05), ex.tf.lookup('odom', frame, t + 0.05)
            speed = 0.0 if a is None or b is None else \
                np.degrees(rotation_angle(a[:3, :3].T @ b[:3, :3])) / 0.1
            nodes.append({'stamp': t, 'depth': depth, 'odom': odom, 'live': live, 'speed': speed,
                          'sharp': -1.0, 'jpeg': None})
        nodes.sort(key=lambda n: n['stamp'])
        stamps = np.array([n['stamp'] for n in nodes])
        conns = [c for c in reader.connections if c.topic == COLOR_TOPIC]
        photos = []
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            photos.append((stamp_of(msg), bytes(msg.data)))
    with ThreadPoolExecutor() as pool:
        scores = list(pool.map(lambda p: sharpness(p[1]), photos))
    for (t, jpeg), score in zip(photos, scores):
        for i in np.nonzero(np.abs(stamps - t) <= 0.1)[0]:
            if score > nodes[i]['sharp']:
                T = ex.tf.lookup('odom', ex.color_frame, t)
                if T is not None:
                    nodes[i].update(sharp=score, jpeg=jpeg, T_d_c=invert(nodes[i]['odom']) @ T)
    LOG.info('%d depth images with a photo, %d photos in the recording',
             sum(n['jpeg'] is not None for n in nodes), len(photos))
    return [n for n in nodes if n['jpeg'] is not None]


def photo(ex: Extractor, node: Dict) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(node['jpeg'], np.uint8), cv2.IMREAD_COLOR)
    return cv2.remap(img, *ex.maps, cv2.INTER_LINEAR) if ex.maps is not None else img


def features(ex: Extractor, node: Dict, Kd: np.ndarray, max_features: int = 2500):
    """SIFT points of the photo that have a depth, as 3D points in the depth camera."""
    img = cv2.cvtColor(photo(ex, node), cv2.COLOR_BGR2GRAY)
    kp, desc = cv2.SIFT_create(max_features, contrastThreshold=0.01).detectAndCompute(img, None)
    if desc is None:
        return None
    uv = np.array([k.pt for k in kp], np.float64)
    K2 = ex.K.copy()
    K2[:2] /= 2
    size = (ex.size[0] // 2, ex.size[1] // 2)
    z = register_depth(node['depth'], Kd, invert(node['T_d_c']), K2, size, 5.0)
    u, v = (uv / 2).astype(int).T
    d = z[v.clip(0, size[1] - 1), u.clip(0, size[0] - 1)].astype(np.float64)
    p = np.stack([(uv[:, 0] - ex.K[0, 2]) / ex.K[0, 0] * d,
                  (uv[:, 1] - ex.K[1, 2]) / ex.K[1, 1] * d, d], 1)
    desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-9)).astype(np.float32)
    return {'uv': uv, 'xyz': p, 'has': d > 0, 'desc': torch.from_numpy(desc).cuda().half()}


def match(a, b, ratio: float = 0.8) -> np.ndarray:
    s = a['desc'].float() @ b['desc'].float().T
    best, j = s.topk(2, dim=1)
    back = s.argmax(0)
    i = torch.arange(len(j), device=j.device)
    d = (2 - 2 * best).clamp(min=0).sqrt()
    ok = (back[j[:, 0]] == i) & (d[:, 0] < ratio * d[:, 1])
    return torch.stack([i[ok], j[ok, 0]], 1).cpu().numpy()


def relative_pose(a, b, m: np.ndarray, K: np.ndarray):
    """T_a_b between both colour cameras from matches, or None. Checked with b's own depth."""
    m = m[a['has'][m[:, 0]]]
    if len(m) < 15:
        return None
    X, uv = a['xyz'][m[:, 0]], b['uv'][m[:, 1]]
    ok, r, t, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=300, reprojectionError=3.0,
                                       confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < 15 or len(inl) < 0.35 * len(m):
        return None
    inl = inl[:, 0]
    r, t = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, r, t)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t[:, 0]
    both = inl[b['has'][m[inl, 1]]]
    if len(both) < 8 or np.ptp(uv[inl], axis=0).max() < 120:
        return None
    err = np.linalg.norm(X[both] @ T[:3, :3].T + T[:3, 3] - b['xyz'][m[both, 1]], axis=1)
    z = b['xyz'][m[both, 1], 2]
    if np.median(err / z) > 0.035:
        return None
    return invert(T), len(inl)


def find_edges(ex: Extractor, nodes: List[Dict], Kd: np.ndarray, max_pairs: int = 25000):
    with ThreadPoolExecutor() as pool:
        feats = list(pool.map(lambda n: features(ex, n, Kd), nodes))
    n = len(nodes)
    live = np.array([x['live'] for x in nodes])
    look = live[:, :3, 3] + 1.5 * live[:, :3, 2]
    i, j = np.triu_indices(n, 1)
    gap = j - i
    angle = np.einsum('ij,ij->i', live[i, :3, 2], live[j, :3, 2])
    # the live poses only suggest which photos may show the same place
    loop = (gap > 10) & (np.linalg.norm(look[i] - look[j], axis=1) < 1.8) & (angle > 0.5)
    near = np.isin(gap, (1, 2, 3, 5, 8))
    pick = np.nonzero(loop)[0]
    if len(pick) > max_pairs:
        pick = np.random.default_rng(0).choice(pick, max_pairs, replace=False)
    pairs = [(a, b) for a, b in zip(np.r_[i[near], i[pick]], np.r_[j[near], j[pick]])
             if feats[a] and feats[b] and len(feats[a]['uv']) > 30 and len(feats[b]['uv']) > 30]

    def solve(job):
        a, b, m = job
        r = relative_pose(feats[a], feats[b], m, ex.K)
        if r is None:
            return None
        return a, b, nodes[a]['T_d_c'] @ r[0] @ invert(nodes[b]['T_d_c']), r[1]

    edges = []
    with ThreadPoolExecutor() as pool:
        for k in range(0, len(pairs), 1000):
            jobs = [(a, b, match(feats[a], feats[b])) for a, b in pairs[k:k + 1000]]
            edges += [e for e in pool.map(solve, [q for q in jobs if len(q[2]) >= 15]) if e]
    far = sum(b - a > 10 for a, b, _, _ in edges)
    LOG.info('%d photo pairs tried: %d matches between neighbours, %d loop closures',
             len(pairs), len(edges) - far, far)
    return edges


def _log(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_rotvec()], 1)


def _inv(T: np.ndarray) -> np.ndarray:
    out = np.tile(np.eye(4), (len(T), 1, 1))
    out[:, :3, :3] = T[:, :3, :3].transpose(0, 2, 1)
    out[:, :3, 3] = -np.einsum('nij,nj->ni', out[:, :3, :3], T[:, :3, 3])
    return out


def solve_graph(T: np.ndarray, i, j, Z, sigma, robust, iterations: int = 40):
    """Pose graph. Z[k] is the measured T_i_j, sigma [k,2] its error in m and rad. Edges with
    robust[k] are down-weighted when they disagree with the rest. Returns poses, weights."""
    n, m = len(T), len(i)
    T, Zi = T.copy(), _inv(Z)
    W = np.repeat(1 / sigma, 3, axis=1)
    for it in range(iterations):
        mu = max(1.0, 100.0 * 0.6 ** it)  # start trusting all edges, then get strict
        E = Zi @ _inv(T[i]) @ T[j]
        r = _log(E) * W
        c = 9.0 * mu
        w = np.where(robust, (c / (c + (r ** 2).sum(1))) ** 2, 1.0)
        A = _inv(T[j]) @ T[i]                                 # adjoint: motion of i seen from j
        R, t = A[:, :3, :3], A[:, :3, 3]
        S = np.zeros((m, 3, 3))
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -t[:, 2], t[:, 1], -t[:, 0]
        S -= S.transpose(0, 2, 1)
        Ad = np.zeros((m, 6, 6))
        Ad[:, :3, :3], Ad[:, 3:, 3:], Ad[:, :3, 3:] = R, R, S @ R
        Rz = E[:, :3, :3]                                     # translation error is in Z's frame
        Jj = np.zeros((m, 6, 6))
        Jj[:, :3, :3], Jj[:, 3:, 3:] = Rz, np.eye(3)
        s = W[:, :, None] * np.sqrt(w)[:, None, None]
        Jj = Jj * s
        Ji = -Jj @ Ad
        row = np.arange(6 * m).reshape(m, 6)
        rows = np.broadcast_to(row[:, :, None], (m, 6, 6))
        ci = np.broadcast_to((6 * i[:, None] + np.arange(6))[:, None], (m, 6, 6))
        cj = np.broadcast_to((6 * j[:, None] + np.arange(6))[:, None], (m, 6, 6))
        J = sparse.csr_matrix((np.r_[Ji.ravel(), Jj.ravel()],
                               (np.r_[rows.ravel(), rows.ravel()], np.r_[ci.ravel(), cj.ravel()])),
                              shape=(6 * m, 6 * n))
        H = J.T @ J + sparse.diags(np.r_[np.full(6, 1e8), np.full(6 * n - 6, 1e-6)])
        x = -spsolve(H.tocsc(), J.T @ (r * np.sqrt(w)[:, None]).ravel()).reshape(n, 6)
        T[:, :3, 3] += np.einsum('nij,nj->ni', T[:, :3, :3], x[:, :3])
        T[:, :3, :3] = T[:, :3, :3] @ Rotation.from_rotvec(x[:, 3:]).as_matrix()
        if mu == 1.0 and np.abs(x).max() < 1e-5:
            break
    return T, w


def robot_trajectory(ex: Extractor, nodes: List[Dict]):
    """The path of the robot's own SLAM with every loop closure applied to the past, or None.

    slam_toolbox gives the corrected x, y of all its scans, but not their heading and time. The time
    comes from its /pose message per scan (same order), the heading from the odometry between the
    scans, fitted to the corrected positions."""
    last = None
    with open_bag(ex.bag) as reader:
        conns = [c for c in reader.connections if c.topic == SLAM_TOPIC]
        # an empty list would mean all topics
        for conn, _t, raw in reader.messages(connections=conns) if conns else ():
            last = reader.deserialize(raw, conn.msgtype).data
    if last is None:
        return None
    data = json.loads(last)
    # if the recording started later than the SLAM, the first scans have no time: count from the end
    graph, scans = sorted(data['nodes']), sorted(data['scans'])
    k = min(len(graph), len(scans))
    if k < 10:
        LOG.warning('The recorded SLAM trajectory has only %d scans', k)
        return None
    xy, live = np.array(graph[-k:])[:, 1:], np.array(scans[-k:])
    base = 'base_footprint' if 'base_footprint' in ex.tf.frames() else 'base_link'
    odom = [ex.tf.lookup('odom', base, t) for t in live[:, 0]]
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
    T, _ = solve_graph(T, np.r_[np.arange(1, n), np.zeros(n, int)],
                       np.r_[np.arange(2, n + 1), np.arange(1, n + 1)],
                       np.concatenate([step, fix]), sigma, np.zeros(2 * n - 1, bool))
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


def optimize(nodes: List[Dict], edges) -> np.ndarray:
    """Depth camera poses in the map frame, one per node."""
    n = len(nodes)
    odom = np.array([x['odom'] for x in nodes])
    a, b = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    Z = np.array([e[2] for e in edges])
    # wheels and depth camera may disagree about the length of a metre: the cloud is made of depth
    lo = np.linalg.norm((_inv(odom[a]) @ odom[b])[:, :3, 3], axis=1)
    lz = np.linalg.norm(Z[:, :3, 3], axis=1)
    use = (lo > 0.10) & (b - a <= 10)
    scale = float(np.clip(np.median(lz[use] / lo[use]), 0.9, 1.1)) if use.sum() > 30 else 1.0
    LOG.info('Depth camera / odometry distance: %.3f (%d pairs)', scale, use.sum())
    odom[:, :3, 3] = odom[0, :3, 3] + scale * (odom[:, :3, 3] - odom[0, :3, 3])
    step = _inv(odom[:-1]) @ odom[1:]
    dist = np.linalg.norm(step[:, :3, 3], axis=1)
    turn = np.linalg.norm(Rotation.from_matrix(step[:, :3, :3]).as_rotvec(), axis=1)
    s_odom = np.stack([0.003 + 0.05 * dist + 0.02 * turn, 0.002 + 0.05 * turn], 1)
    inl = np.array([e[3] for e in edges])
    s_vis = np.stack([0.015 * np.sqrt(60 / np.minimum(inl, 200)),
                      0.006 * np.sqrt(60 / np.minimum(inl, 200))], 1)
    i, j = np.r_[np.arange(n - 1), a], np.r_[np.arange(1, n), b]
    T, w = solve_graph(odom, i, j, np.concatenate([step, Z]), np.concatenate([s_odom, s_vis]),
                       np.r_[np.zeros(n - 1, bool), np.ones(len(edges), bool)])
    w = w[n - 1:]
    far = b - a > 10
    E = _log(_inv(Z) @ _inv(T[a]) @ T[b])
    good = w > 0.25
    LOG.info('Pose graph: %d of %d loop closures used, they now agree to %.1f cm and %.2f deg '
             '(median)', (good & far).sum(), far.sum(),
             100 * np.median(np.linalg.norm(E[good & far, :3], axis=1)),
             np.degrees(np.median(np.linalg.norm(E[good & far, 3:], axis=1))))
    # back into the robot's map: shift and turn about the vertical axis only, the floor stays level
    live = np.array([x['live'] for x in nodes])
    _, R, _ = umeyama(T[:, :3, 3] * [1, 1, 0], live[:, :3, 3] * [1, 1, 0], with_scale=False)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    G = np.eye(4)
    G[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
    G[:3, 3] = np.median(live[:, :3, 3] - T[:, :3, 3] @ G[:3, :3].T, axis=0)
    T = G @ T
    d = np.linalg.norm(T[:, :3, 3] - live[:, :3, 3], axis=1)
    LOG.info('Difference to the live SLAM path: median %.1f cm, max %.1f cm', 100 * np.median(d),
             100 * d.max())
    return T
