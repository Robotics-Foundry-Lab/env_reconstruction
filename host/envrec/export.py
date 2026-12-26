"""Writes the dots and the photos of the camera path.

The dots are a coloured point cloud (binary PLY: float x y z, uchar red green blue).

The same file is uploaded to the robot: the 3D Scans tab draws it as points. It also opens in
CloudCompare, MeshLab and Open3D. Coordinates are the robot's map frame (x forward, y left, z up,
metres).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

PHOTO_WIDTH = 960       # px, of the photos along the path. Those of the objects have all pixels


def write_cloud(path: Path, p: np.ndarray, rgb: np.ndarray):
    """Point cloud with 8 bit colours, for CloudCompare, MeshLab, Open3D."""
    data = np.empty(len(p), [('p', '<f4', 3), ('c', 'u1', 3)])
    data['p'], data['c'] = p, np.round(rgb * 255)
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(p)}']
    header += [f'property float {a}' for a in 'xyz']
    header += [f'property uchar {a}' for a in ('red', 'green', 'blue')]
    path.write_bytes(('\n'.join(header + ['end_header']) + '\n').encode('ascii') + data.tobytes())


def write_photos(folder: Path, rec, photos: List[Dict], again: bool = False):
    """photo_<number>.jpg for each place of the camera path, without lens distortion: what the robot saw,
    for the replay. again: also those that are there."""
    if again:
        for old in folder.glob('photo_*.jpg'):
            old.unlink()

    def write(k: int):
        path = folder / f'photo_{k:04d}.jpg'
        if path.exists():
            return
        image = rec.decode_photo(photos[k]['jpeg'])[..., ::-1]
        h, w = image.shape[:2]
        if w > PHOTO_WIDTH:
            image = cv2.resize(image, (PHOTO_WIDTH, round(h * PHOTO_WIDTH / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 72])
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(write, range(len(photos))))


def path_photos(folder: Path, count: int) -> List[str]:
    """The files of write_photos(), empty if one is missing."""
    files = [f'photo_{k:04d}.jpg' for k in range(count)]
    return files if all((folder / f).exists() for f in files) else []
