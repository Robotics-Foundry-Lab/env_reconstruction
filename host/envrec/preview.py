"""A rough point cloud in seconds, to see what a recording shows before the real one is built.

The path is fitted to the depth images only, not to the photos. Then the dots of some depth images are
put into cells of 3 cm as they are, without NVBLOX, and get the colours of the photo taken at the same time.
Walls are thicker and there is more noise than in the real point cloud, and outdoors things may be doubled.
"""

from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import time
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .bagdata import COLOR_TOPIC, open_bag, open_recording, stamp_of
from .export import write_cloud
from .geometry import invert
from .path import camera_path, parts_of
from .refine import choose, refine
from .visual import photos_of, WORKERS

LOG = logging.getLogger('envrec.preview')
CELL = 0.03             # m
MOST = 1500             # depth images
AROUND = 4              # cells: dots stay if two images saw something in the same block of this size
APART = 3.0             # times as far apart as those that are compared for the path: 24 cm or 12 deg
SKIP = 2                # pixels
EDGE = 0.12             # of the distance: more between neighbours is the edge of something, the dots there float


def tensor(x) -> torch.Tensor:
    return torch.tensor(np.asarray(x), dtype=torch.float32, device='cuda')


def photos_at(rec, wanted: Dict[float, int]) -> Iterator[Tuple[int, np.ndarray]]:
    """The photos of these times, half as large."""
    def decode(item):
        return item[0], rec.decode_photo(item[1])[::2, ::2]
    with ThreadPoolExecutor(WORKERS) as pool, open_bag(rec.bag) as reader:
        batch: List = []
        for conn, _t, raw in reader.messages(connections=[c for c in reader.connections if c.topic == COLOR_TOPIC]):
            msg = reader.deserialize(raw, conn.msgtype)
            if stamp_of(msg) in wanted:
                batch.append((wanted[stamp_of(msg)], bytes(msg.data)))
            if len(batch) == 32:
                yield from pool.map(decode, batch)
                batch = []
        yield from pool.map(decode, batch)


def join(cells: torch.Tensor, sums: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """One row per cell, with the sums of all its rows."""
    cells, which = torch.unique(cells, return_inverse=True)
    return cells, torch.zeros((len(cells), sums.shape[1]), device='cuda').index_add_(0, which, sums)


def block(cells: torch.Tensor) -> torch.Tensor:
    """The larger block each cell is in."""
    x, y, z = cells >> 42, (cells >> 21) & (2 ** 21 - 1), cells & (2 ** 21 - 1)
    return ((x // AROUND) << 42) | ((y // AROUND) << 21) | (z // AROUND)


def seen_twice(cells: torch.Tensor, views: torch.Tensor) -> torch.Tensor:
    """Which cells are in a block that several images saw. views: the blocks of every image."""
    blocks, times = torch.unique(views, return_counts=True)
    return torch.isin(block(cells), blocks[times > 1])


def build(bag: Path, file: Path, far: float = 4.0) -> int:
    t0 = time.time()
    rec = open_recording(bag)
    nodes, poses, _ = camera_path(rec)
    parts = parts_of(rec)
    if parts and len(parts) > 1:
        rec.depth_error = rec.known_error or 0.0        # the match has fitted the paths already
    else:
        poses, rec.depth_error = refine(rec, nodes, poses, photos=False)
    key = choose(nodes, poses, MOST, APART)
    LOG.info('%d of %d depth images', len(key), len(nodes))
    number = {nodes[k]['stamp']: n for n, k in enumerate(key)}
    T = poses[key]

    info = rec.depth_info
    K = np.array(info.k, float).reshape(3, 3)
    v, u = torch.meshgrid(torch.arange(0, info.height, SKIP, device='cuda'),
                          torch.arange(0, info.width, SKIP, device='cuda'), indexing='ij')
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1).float()
    points: List[torch.Tensor] = [torch.zeros((0, 3))] * len(key)
    for stamp, depth in rec.depth_images(number):
        z = tensor(depth)[::SKIP, ::SKIP]
        ok = (z > 0.25) & (z < far)
        wide = torch.where(ok, z, 1e3)[None, None]
        nearest = -F.max_pool2d(-wide, 3, 1, 1)[0, 0]
        ok &= z - nearest < EDGE * z
        points[number[stamp]] = (ray[ok] * z[ok][:, None]).cpu()

    # the photo next to each, and the way from the depth camera to it
    which = np.repeat(np.arange(len(parts)), parts)[key] if parts else np.zeros(len(key), int)
    cells, sums, views = [], [], []
    done = 0
    for one, source in enumerate(getattr(rec, 'parts', [rec])):
        mine = np.nonzero(which == one)[0]
        stamps = np.array([nodes[key[n]]['stamp'] for n in mine])
        near = {t: int(mine[k]) for k, t in photos_of(source, stamps)} if len(mine) else {}
        when = {n: t for t, n in near.items()}
        k2 = source.K.copy()
        k2[:2] /= 2
        for n, photo in photos_at(source, near):
            done += 1
            if done % 50 == 0:
                LOG.info('  depth image %d of %d', done, len(key))
            M = source.tf.lookup('odom', source.color_frame, when[n])
            if M is None or not len(points[n]):
                continue
            C = tensor(invert(M) @ nodes[key[n]]['odom'])
            p = points[n].cuda()
            q = p @ C[:3, :3].T + C[:3, 3]
            at = torch.round(q[:, :2] / q[:, 2:].clamp(min=0.05) * tensor(k2[[0, 1], [0, 1]]) + tensor(k2[:2, 2])).long()
            h, w = photo.shape[:2]
            ok = (q[:, 2] > 0.05) & (at >= 0).all(1) & (at[:, 0] < w) & (at[:, 1] < h)
            p, at = p[ok], at[ok]
            rgb = torch.tensor(photo, device='cuda')[at[:, 1], at[:, 0]].float() / 255
            x = p @ tensor(T[n][:3, :3]).T + tensor(T[n][:3, 3])
            c = torch.floor(x / CELL).long() + 2 ** 20
            c = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
            c, s = join(c, torch.cat([x, rgb, torch.ones_like(x[:, :1])], 1))
            # each image counts once per cell, close ones more
            say = s[:, 6:] * p[:, 2].median().clamp(min=0.5) ** 2
            cells.append(c)
            sums.append(s / say)
            views.append(torch.unique(block(c)))
            if len(cells) == 50:
                c, s = join(torch.cat(cells), torch.cat(sums))
                cells, sums = [c], [s]
    if not cells:
        raise SystemExit('No depth image has a photo of the same time')
    c, s = join(torch.cat(cells), torch.cat(sums))
    s = s[seen_twice(c, torch.cat(views))]      # seen in one image only: mostly noise
    p, rgb = s[:, :3] / s[:, 6:7], (s[:, 3:6] / s[:, 6:7]).clamp(0, 1)
    if not len(p):
        raise SystemExit('The depth images show nothing twice: no preview')
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_suffix('.new')
    write_cloud(new, p.cpu().numpy(), rgb.cpu().numpy())
    new.replace(file)
    LOG.info('Preview: %d dots, %.0f s', len(p), time.time() - t0)
    return len(p)
