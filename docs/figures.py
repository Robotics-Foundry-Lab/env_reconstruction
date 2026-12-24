"""Draws the figures of the README: path_correction.png and surface_voxels.png.

    pip install matplotlib numpy scipy opencv-python-headless rosbags
    python docs/figures.py

path_correction runs the real host/envrec/path.py on a made-up lap with exaggerated drift.
surface_voxels is a 2D sketch of what NVBLOX and host/envrec/dots.py do in 3D.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Obj

import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'host'))
from envrec import path as envpath  # noqa: E402

RED, BLUE, GREY, DARK = '#d1495b', '#1f6feb', '#8b949e', '#24292f'
plt.rcParams.update({'font.size': 10, 'text.color': DARK,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})


def pose(x, y, yaw):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:2, 3] = x, y
    return T


def lap(w=4.0, h=2.6, r=0.5, v=0.25, dt=0.05, extra=0.9):
    """Steps (forward, turn) of a lap around a rounded rectangle that goes on a bit after it."""
    sides, steps = [w / 2 - r, h - 2 * r, w - 2 * r, h - 2 * r, w / 2 - r + extra], []
    for k, side in enumerate(sides):
        steps += [(v * dt, 0.0)] * round(side / (v * dt))
        if k < 4:
            n = round(r * np.pi / 2 / (v * dt))
            steps += [(r * np.pi / 2 / n, np.pi / 2 / n)] * n
    return np.array(steps), dt


def follow(steps, scale=1.0, bias=0.0):
    T, out = np.eye(4), []
    for d, a in steps:
        out.append(T)
        T = T @ pose(d * scale, 0, a + bias * d)
    return np.array(out)


def path_correction():
    steps, dt = lap()
    true, odom = follow(steps), follow(steps, 1.02, 0.045)
    slam = follow(steps, 1.0, 0.022)            # scan matching halves the drift
    t = np.arange(len(steps)) * dt
    closed = t >= t[-1] - 0.7 / 0.25            # back at the start: the loop closes
    live = np.where(closed[:, None, None], true, slam)
    k = np.arange(0, len(t), 12)                # the scans slam_toolbox keeps
    rng = np.random.default_rng(0)
    graph = true[k][:, :2, 3] + rng.normal(0, 0.002, (len(k), 2))
    msg = json.dumps({
        'nodes': [[n, *p] for n, p in enumerate(graph.tolist())],
        'scans': [[t[i], *live[i][:2, 3], np.arctan2(live[i][1, 0], live[i][0, 0])] for i in k]})

    @contextmanager
    def fake_bag(_):
        yield Obj(connections=[Obj(topic=envpath.SLAM_TOPIC, msgtype='')],
                  messages=lambda connections: [(connections[0], 0, b'')],
                  deserialize=lambda raw, kind: Obj(data=msg))

    envpath.open_bag = fake_bag
    rec = Obj(bag=None, tf=Obj(frames=lambda: ['base_link'],
                               lookup=lambda a, b, s: odom[round(s / dt)]))
    images = np.arange(0, len(t), 3)
    fixed = envpath.smooth_path(rec, [{'stamp': t[i], 'odom': odom[i], 'live': live[i]}
                                      for i in images])
    err = np.linalg.norm(fixed[:, :2, 3] - true[images][:, :2, 3], axis=1)
    print(f'path_correction: error of the solved path at most {100 * err.max():.1f} cm')

    # the wall to the right of the robot, as each depth image would add it to the map
    x0, x1, y0, y1 = -2.6, 2.6, -0.7, 3.3

    def walls(poses):
        out = []
        for T, P in zip(true[images], poses):
            for a in np.radians([-115, -90, -65]):
                d = T[:2, :2] @ [np.cos(a), np.sin(a)]
                with np.errstate(divide='ignore'):
                    s = np.where(d > 0, ([x1, y1] - T[:2, 3]) / d, ([x0, y0] - T[:2, 3]) / d).min()
                out.append(P[:2, :2] @ (s * np.array([np.cos(a), np.sin(a)])) + P[:2, 3])
        return np.array(out).T

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True)
    a, b = axes
    a.plot(*walls(live[images]), '.', ms=2.5, color=DARK, alpha=0.6)
    a.plot(*odom[:, :2, 3].T, '--', color=GREY, lw=1.4, label='odometry: smooth, but drifts')
    a.plot(*live[~closed][:, :2, 3].T, color=RED, lw=2, label='live path (map frame)')
    a.plot(*live[closed][:, :2, 3].T, color=RED, lw=2)
    j = int(np.argmax(closed))
    a.annotate('', live[j][:2, 3], live[j - 1][:2, 3],
               arrowprops={'arrowstyle': '->', 'color': DARK, 'lw': 1.6, 'shrinkA': 0, 'shrinkB': 0})
    a.annotate('the loop closes:\nthe live pose jumps', live[j][:2, 3], (0.1, 0.85), ha='center',
               arrowprops={'arrowstyle': '-', 'color': GREY, 'shrinkB': 8})
    a.set_title('During the scan: walls seen before and after\nthe jump appear twice')
    b.plot(*walls(fixed), '.', ms=2.5, color=DARK, alpha=0.6)
    b.plot(*live[~closed][:, :2, 3].T, color=RED, lw=1, alpha=0.4, label='live path')
    b.plot(*fixed[:, :2, 3].T, color=BLUE, lw=2, label='path after the pose graph')
    b.plot(*graph.T, 'o', ms=3.5, color='white', mec=BLUE, label='lidar scans (nodes of the graph)')
    b.set_title('After the pose graph: one path without jumps,\neach wall once')
    for ax in axes:
        ax.plot(0, 0, 'o', color=DARK, ms=6, zorder=5)
        ax.text(-0.08, 0.1, 'start', ha='right')
        ax.set_aspect('equal')
        ax.axis('off')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.03), frameon=False, fontsize=9)
    save(fig, 'path_correction')


def surface_voxels():
    """Side view of a floor and a wall, 2 cm voxels."""
    size, nx, nz, wall = 0.02, 27, 19, 0.413
    x0, z0, floor = 0.0, -0.10, 0.007
    cx, cz = x0 + (np.arange(nx) + 0.5) * size, z0 + (np.arange(nz) + 0.5) * size
    X, Z = np.meshgrid(cx, cz)
    trunc, total, weight = 4 * size, np.zeros(X.shape), np.zeros(X.shape)
    for ex, ez in [(-0.5, 0.45), (-0.3, 0.5), (-0.1, 0.55), (0.05, 0.5)]:
        dx, dz = X - ex, Z - ez
        r = np.hypot(dx, dz)
        with np.errstate(divide='ignore'):
            hit = np.minimum(np.where(dx > 0, (wall - ex) / dx, np.inf),
                             np.where(dz < 0, (floor - ez) / dz, np.inf)) * r
        d = hit - r                             # along the ray: > 0 in front of the surface
        seen = d > -trunc
        total += np.where(seen, np.minimum(d, trunc), 0)
        weight += seen
    tsdf = np.where(weight > 0, total / np.maximum(weight, 1), np.nan)
    behind = tsdf <= 0
    height = np.minimum(Z - floor, wall - X)    # straight to the surface, > 0 in front
    keep = behind & (height > -size) & (height < 0.5 * size)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for ax, title in zip(axes, ('1. Fused distances: blue in front of the\nsurface, red behind it, '
                                'grey never seen', '2. Dots: only the outer layer of voxels\nbehind '
                                'the surface')):
        for (i, j), d in np.ndenumerate(tsdf):
            at = (x0 + j * size, z0 + i * size)
            if ax is axes[0]:
                color = '#e6e8eb' if np.isnan(d) else plt.cm.RdBu(0.5 + 0.38 * d / trunc)
            else:
                color = '#8ab4f8' if keep[i, j] else '#f3d9d6' if behind[i, j] else 'white'
            ax.add_patch(Rectangle(at, size, size, fc=color, ec='#d0d7de', lw=0.4))
        ax.plot([x0, wall, wall], [floor, floor, z0 + nz * size], color=DARK, lw=2)
        ax.set_xlim(x0 - 0.005, x0 + nx * size + 0.005)
        ax.set_ylim(z0 - 0.005, z0 + nz * size + 0.005)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title)
    axes[1].plot(X[keep], Z[keep], 'o', color=BLUE, ms=4)
    note = {'arrowstyle': '-', 'color': DARK, 'lw': 0.8}
    axes[0].annotate('surface: distance = 0', (0.2, floor), (0.12, 0.09), arrowprops=note,
                     bbox={'fc': 'white', 'ec': 'none', 'pad': 2.5})
    axes[1].annotate('dot in the centre of its voxel', (cx[7], Z[keep & (X < 0.3)][0]), (0.05, 0.09),
                     arrowprops=note)
    axes[1].annotate('deeper voxels are dropped', (0.25, floor - 2.4 * size), (0.16, -0.093),
                     arrowprops=note, bbox={'fc': 'white', 'ec': 'none', 'pad': 1.5})
    save(fig, 'surface_voxels')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / f'{name}.png', facecolor='white', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    path_correction()
    surface_voxels()
