"""Writes the dots: as a plain coloured point cloud, and for the web UI.

The 3D Scans tab shows Gaussian splats, so each dot becomes one small, round, opaque splat in the
usual 3DGS PLY layout, compressed to .sog. Coordinates are the robot's map frame (x forward,
y left, z up, metres).
"""

import logging
from pathlib import Path
import shutil
import subprocess
from typing import Optional

import numpy as np

LOG = logging.getLogger('envrec.export')
SH_C0 = 0.28209479177387814


def write_cloud(path: Path, p: np.ndarray, rgb: np.ndarray):
    """Point cloud with 8 bit colours, for CloudCompare, MeshLab, Open3D."""
    data = np.empty(len(p), [('p', '<f4', 3), ('c', 'u1', 3)])
    data['p'], data['c'] = p, np.round(rgb * 255)
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(p)}']
    header += [f'property float {a}' for a in 'xyz']
    header += [f'property uchar {a}' for a in ('red', 'green', 'blue')]
    path.write_bytes(('\n'.join(header + ['end_header']) + '\n').encode('ascii') + data.tobytes())


def write_splats(path: Path, p: np.ndarray, rgb: np.ndarray, radius: float):
    """One round splat per dot. Values are the raw parameters: log scale, logit opacity,
    quaternion w x y z."""
    n = len(p)
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
             'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.zeros((n, len(names)), '<f4')
    data[:, 0:3] = p
    data[:, 6:9] = (rgb - 0.5) / SH_C0
    data[:, 9] = 6.0
    data[:, 10:13] = np.log(radius)
    data[:, 13] = 1.0
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}']
    header += [f'property float {name}' for name in names] + ['end_header']
    path.write_bytes(('\n'.join(header) + '\n').encode('ascii') + data.tobytes())


def to_web(ply: Path, out_dir: Path) -> Optional[Path]:
    """Compresses the PLY for the browser with PlayCanvas splat-transform (.sog, ~15x smaller).
    Falls back to the PLY itself, the web UI reads both."""
    target = out_dir / 'scene.sog'
    target.unlink(missing_ok=True)  # never take a stale or half written file for the result
    tool = shutil.which('splat-transform')
    if tool:
        cmd = [tool, '-q', '-g', 'cpu', '-w', str(ply), str(target)]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode == 0 and target.exists():
                return target
            LOG.warning('splat-transform failed (%s): %s', result.returncode,
                        (result.stderr or result.stdout)[-2000:])
        except subprocess.TimeoutExpired:
            LOG.warning('splat-transform took longer than 10 min')
        target.unlink(missing_ok=True)
    LOG.warning('Uploading the uncompressed PLY instead')
    return None
