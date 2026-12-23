"""Writes the dots as a coloured point cloud (binary PLY: float x y z, uchar red green blue).

The same file is uploaded to the robot: the 3D Scans tab draws it as points. It also opens in
CloudCompare, MeshLab and Open3D. Coordinates are the robot's map frame (x forward, y left, z up,
metres).
"""

from pathlib import Path

import numpy as np


def write_cloud(path: Path, p: np.ndarray, rgb: np.ndarray):
    """Point cloud with 8 bit colours, for CloudCompare, MeshLab, Open3D."""
    data = np.empty(len(p), [('p', '<f4', 3), ('c', 'u1', 3)])
    data['p'], data['c'] = p, np.round(rgb * 255)
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(p)}']
    header += [f'property float {a}' for a in 'xyz']
    header += [f'property uchar {a}' for a in ('red', 'green', 'blue')]
    path.write_bytes(('\n'.join(header + ['end_header']) + '\n').encode('ascii') + data.tobytes())
