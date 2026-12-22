"""Camera poses for training: COLMAP structure from motion, put into the robot's map frame.

The robot's poses (wheel odometry + VSLAM + lidar SLAM) are good to a few centimetres and
degrees, which is too coarse for sharp splats. COLMAP refines them from the images:
  1. SIFT features in every keyframe (fixed, known intrinsics)
  2. matching only image pairs the robot poses say can overlap: neighbours in time plus
     nearby views from other times (loop closures), far fewer than all pairs
  3. incremental mapping
  4. a similarity transform (scale, rotation, translation; RANSAC against outliers) from the
     COLMAP model to the robot's camera positions, so the model is in metres in `map`
If COLMAP registers too few images or does not agree with the robot, the robot poses are used.
"""

import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .geometry import quat_to_matrix, robust_sim3

LOG = logging.getLogger('envrec.sfm')


def colmap(*args: str, log: Path):
    cmd = ['colmap', *args]
    LOG.info('$ %s', ' '.join(cmd))
    with open(log, 'a') as fh:
        fh.write('\n$ ' + ' '.join(cmd) + '\n')
        fh.flush()
        result = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f'colmap {args[0]} failed (exit {result.returncode}), see {log}')


def make_pairs(frames: List[Dict], sequential: int = 8, radius: float = 1.5,
               max_angle_deg: float = 60.0, per_image: int = 25) -> List[Tuple[str, str]]:
    T = np.array([f['T_world_cam'] for f in frames])
    centers = T[:, :3, 3]
    axes = T[:, :3, 2]  # optical axis (z) in the world
    names = [f'{f["name"]}.jpg' for f in frames]
    pairs = set()
    n = len(frames)
    for i in range(n):
        for j in range(i + 1, min(n, i + 1 + sequential)):
            pairs.add((i, j))
    tree = cKDTree(centers)
    cos_max = np.cos(np.radians(max_angle_deg))
    for i in range(n):
        near = tree.query_ball_point(centers[i], radius)
        near = [j for j in near if j != i and float(axes[i] @ axes[j]) >= cos_max]
        near.sort(key=lambda j: np.linalg.norm(centers[j] - centers[i]))
        for j in near[:per_image]:
            pairs.add((min(i, j), max(i, j)))
    return [(names[i], names[j]) for i, j in sorted(pairs)]


def read_model(txt: Path):
    """images.txt / points3D.txt -> {name: T_world_cam}, points [N,3], colors [N,3] (0-255)."""
    poses = {}
    with open(txt / 'images.txt') as fh:
        lines = [l for l in fh if not l.startswith('#')]
    for line in lines[0::2]:
        parts = line.split()
        if len(parts) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, parts[1:8])
        R_cw = quat_to_matrix([qx, qy, qz, qw])
        T = np.eye(4)
        T[:3, :3] = R_cw.T
        T[:3, 3] = -R_cw.T @ np.array([tx, ty, tz])
        poses[parts[9]] = T
    pts, cols = [], []
    with open(txt / 'points3D.txt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            parts = line.split()
            pts.append([float(v) for v in parts[1:4]])
            cols.append([int(v) for v in parts[4:7]])
    return poses, np.array(pts, float).reshape(-1, 3), np.array(cols, np.uint8).reshape(-1, 3)


def run_colmap(ds: Path, frames: List[Dict], camera: Dict, gpu: bool) -> Optional[Path]:
    work = ds / 'colmap'
    if work.exists():
        shutil.rmtree(work)
    (work / 'sparse').mkdir(parents=True)
    log = work / 'colmap.log'
    db = work / 'database.db'
    use_gpu = '1' if gpu else '0'
    threads = str(os.cpu_count() or 4)
    params = f'{camera["fx"]},{camera["fy"]},{camera["cx"]},{camera["cy"]}'
    colmap('feature_extractor', '--database_path', str(db), '--image_path', str(ds / 'images'),
           '--ImageReader.camera_model', 'PINHOLE', '--ImageReader.single_camera', '1',
           '--ImageReader.camera_params', params, '--SiftExtraction.use_gpu', use_gpu,
           '--SiftExtraction.num_threads', threads,
           '--SiftExtraction.max_num_features', '8192', log=log)
    pairs = make_pairs(frames)
    (work / 'pairs.txt').write_text(''.join(f'{a} {b}\n' for a, b in pairs))
    LOG.info('Matching %d image pairs (of %d possible)', len(pairs),
             len(frames) * (len(frames) - 1) // 2)
    colmap('matches_importer', '--database_path', str(db), '--match_list_path',
           str(work / 'pairs.txt'), '--match_type', 'pairs', '--SiftMatching.use_gpu', use_gpu,
           '--SiftMatching.num_threads', threads, log=log)
    colmap('mapper', '--database_path', str(db), '--image_path', str(ds / 'images'),
           '--output_path', str(work / 'sparse'), '--Mapper.num_threads', threads,
           '--Mapper.ba_refine_focal_length', '0', '--Mapper.ba_refine_principal_point', '0',
           '--Mapper.ba_refine_extra_params', '0', log=log)
    best, best_n = None, 0
    for model in sorted((work / 'sparse').iterdir()):
        txt = work / f'txt_{model.name}'
        txt.mkdir(exist_ok=True)
        colmap('model_converter', '--input_path', str(model), '--output_path', str(txt),
               '--output_type', 'TXT', log=log)
        n = sum(1 for l in open(txt / 'images.txt') if l.strip() and not l.startswith('#')) // 2
        LOG.info('COLMAP model %s: %d images', model.name, n)
        if n > best_n:
            best, best_n = txt, n
    return best


def estimate_poses(ds: Path, mode: str = 'sfm', gpu: bool = False,
                   min_registered: float = 0.6, max_error: float = 0.25) -> Dict:
    """Writes ds/poses.json (+ points.npz with sparse points) and returns its content."""
    meta = json.loads((ds / 'frames.json').read_text())
    frames = meta['frames']
    robot = {f'{f["name"]}.jpg': np.array(f['T_world_cam']) for f in frames}
    result = None
    if mode == 'sfm':
        try:
            result = _sfm(ds, frames, meta['camera'], robot, gpu, min_registered, max_error)
        except (RuntimeError, OSError) as exc:
            LOG.warning('Structure from motion failed: %s', exc)
    if result is None:
        LOG.warning('Using the robot poses (less sharp models)')
        result = {'source': 'robot', 'poses': robot, 'points': np.zeros((0, 3)),
                  'colors': np.zeros((0, 3), np.uint8)}
    out = {
        'source': result['source'],
        'scale': result.get('scale'),
        'rms': result.get('rms'),
        'frames': [{'name': f['name'], 'depth': f.get('depth'),
                    'T_world_cam': result['poses'][f'{f["name"]}.jpg'].tolist()}
                   for f in frames if f'{f["name"]}.jpg' in result['poses']],
    }
    (ds / 'poses.json').write_text(json.dumps(out, indent=1))
    np.savez(ds / 'points.npz', points=result['points'], colors=result['colors'])
    LOG.info('Poses: %s for %d of %d keyframes, %d sparse points', out['source'],
             len(out['frames']), len(frames), len(result['points']))
    return out


def _sfm(ds, frames, camera, robot, gpu, min_registered, max_error) -> Optional[Dict]:
    txt = run_colmap(ds, frames, camera, gpu)
    if txt is None:
        LOG.warning('COLMAP built no model')
        return None
    poses, points, colors = read_model(txt)
    names = [n for n in poses if n in robot]
    share = len(names) / len(frames)
    LOG.info('COLMAP registered %d of %d keyframes (%.0f%%)', len(names), len(frames), 100 * share)
    if share < min_registered:
        LOG.warning('Too few keyframes registered (need %.0f%%)', 100 * min_registered)
        return None
    src = np.array([poses[n][:3, 3] for n in names])
    dst = np.array([robot[n][:3, 3] for n in names])
    if np.linalg.norm(dst - dst.mean(0), axis=1).max() < 0.3:
        LOG.warning('The robot hardly moved: cannot scale the COLMAP model')
        return None
    fit = robust_sim3(src, dst, max_error)
    if fit is None:
        LOG.warning('COLMAP and the robot poses do not agree')
        return None
    s, R, t, inliers = fit
    err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
    rms = float(np.sqrt(np.mean(err[inliers] ** 2)))
    LOG.info('Alignment to %s: scale %.3f, %d of %d inliers, rms %.3f m, median %.3f m',
             'robot poses', s, inliers.sum(), len(names), rms, float(np.median(err)))
    if inliers.mean() < 0.5:
        LOG.warning('Fewer than half of the cameras agree with the robot poses')
        return None
    S = np.eye(4)
    S[:3, :3] = s * R
    S[:3, 3] = t
    aligned = {}
    for n in names:
        T = S @ poses[n]
        T[:3, :3] /= s  # keep the rotation orthonormal
        aligned[n] = T
    pts = (s * (R @ points.T)).T + t if len(points) else points
    return {'source': 'sfm', 'poses': aligned, 'points': pts, 'colors': colors,
            'scale': s, 'rms': rms}
