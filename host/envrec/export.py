"""Write the trained Gaussians as 3DGS PLY, clean them up and convert them for the web UI.

The PLY layout is the one of the original 3D Gaussian splatting code (x y z, nx ny nz, f_dc_*,
f_rest_*, opacity, scale_*, rot_*), which every splat viewer and converter reads. The values are
the raw parameters: log scales, logit opacity, quaternion w x y z, SH coefficients. Coordinates
are the robot's map frame (x forward, y left, z up, metres), the web UI shows them as they are.
"""

import logging
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Optional

import numpy as np

LOG = logging.getLogger('envrec.export')


def write_ply(path: Path, splats: Dict[str, np.ndarray]):
    """splats: means [N,3], scales [N,3] (log), quats [N,4] (w x y z), opacities [N] (logit),
    sh0 [N,1,3], shN [N,K,3] (K = 0, 3, 8 or 15)."""
    means = np.asarray(splats['means'], np.float32)
    n = len(means)
    sh0 = np.asarray(splats['sh0'], np.float32).reshape(n, 3)
    shn = np.asarray(splats.get('shN', np.zeros((n, 0, 3))), np.float32)
    # f_rest is stored channel-major: all R coefficients, then G, then B
    rest = shn.transpose(0, 2, 1).reshape(n, -1)
    columns = [means, np.zeros((n, 3), np.float32), sh0, rest,
               np.asarray(splats['opacities'], np.float32).reshape(n, 1),
               np.asarray(splats['scales'], np.float32).reshape(n, 3),
               np.asarray(splats['quats'], np.float32).reshape(n, 4)]
    names = (['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
             + [f'f_rest_{i}' for i in range(rest.shape[1])]
             + ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])
    data = np.ascontiguousarray(np.concatenate(columns, axis=1), dtype='<f4')
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}']
    header += [f'property float {name}' for name in names]
    header += ['end_header']
    with open(path, 'wb') as f:
        f.write(('\n'.join(header) + '\n').encode('ascii'))
        f.write(data.tobytes())


def read_ply(path: Path) -> Dict[str, np.ndarray]:
    """Reads a PLY written by write_ply (binary little endian, float properties only)."""
    with open(path, 'rb') as f:
        names, n = [], 0
        while True:
            line = f.readline().decode('ascii').strip()
            if line.startswith('element vertex'):
                n = int(line.split()[-1])
            elif line.startswith('property float'):
                names.append(line.split()[-1])
            elif line == 'end_header':
                break
        data = np.frombuffer(f.read(n * len(names) * 4), '<f4').reshape(n, len(names))
    col = {name: i for i, name in enumerate(names)}
    rest = sorted((k for k in col if k.startswith('f_rest_')), key=lambda k: int(k[7:]))
    pick = lambda keys: data[:, [col[k] for k in keys]]  # noqa: E731
    shn = pick(rest).reshape(n, 3, -1).transpose(0, 2, 1) if rest else np.zeros((n, 0, 3), np.float32)
    return {
        'means': pick(['x', 'y', 'z']), 'sh0': pick(['f_dc_0', 'f_dc_1', 'f_dc_2']).reshape(n, 1, 3),
        'shN': shn, 'opacities': data[:, col['opacity']],
        'scales': pick(['scale_0', 'scale_1', 'scale_2']),
        'quats': pick(['rot_0', 'rot_1', 'rot_2', 'rot_3']),
    }


def clean(splats: Dict[str, np.ndarray], bounds_min: np.ndarray, bounds_max: np.ndarray,
          min_opacity: float = 0.02, max_scale: float = 1.0) -> Dict[str, np.ndarray]:
    """Drops what only costs size and shows as fog: almost transparent splats, huge splats and
    floaters outside the region the camera measured (bounds from the depth images, map frame)."""
    opacity = 1.0 / (1.0 + np.exp(-splats['opacities']))
    size = np.exp(splats['scales']).max(axis=1)
    means = splats['means']
    inside = np.all((means >= bounds_min) & (means <= bounds_max), axis=1)
    keep = (opacity >= min_opacity) & (size <= max_scale) & inside & np.isfinite(means).all(axis=1)
    LOG.info('Cleanup keeps %d of %d splats (%d transparent, %d huge, %d outside the scan)',
             keep.sum(), len(keep), (opacity < min_opacity).sum(), (size > max_scale).sum(),
             (~inside).sum())
    return {k: v[keep] for k, v in splats.items()}


def to_web(ply: Path, out_dir: Path) -> Optional[Path]:
    """Compresses the PLY for the browser with PlayCanvas splat-transform: .sog is ~15x smaller
    than the PLY. Falls back to the PLY itself (Spark reads both) if the tool fails."""
    target = out_dir / 'scene.sog'
    tool = shutil.which('splat-transform')
    if not tool:
        LOG.warning('splat-transform is not installed')
    else:
        # Clustering the view-dependent colour (SH) takes seconds on the GPU but hours on the CPU,
        # so without a usable GPU (Vulkan) the SH bands are dropped instead
        for options, note in ((['-g', '0'], ''),
                              (['-g', 'cpu', '-H', '0'], ', without view-dependent colour')):
            target.unlink(missing_ok=True)  # never take a stale or half written file for the result
            cmd = [tool, '-q', *options[:2], '-w', str(ply), *options[2:], str(target)]
            LOG.info('Converting for the web%s: %s', note, ' '.join(cmd))
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            except subprocess.TimeoutExpired:
                LOG.warning('splat-transform took longer than 10 min')
                continue
            if result.returncode == 0 and target.exists():
                return target
            LOG.warning('splat-transform failed (%s): %s', result.returncode,
                        (result.stderr or result.stdout)[-2000:])
        target.unlink(missing_ok=True)
    LOG.warning('Uploading the uncompressed PLY instead')
    return None
