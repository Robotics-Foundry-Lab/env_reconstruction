"""Distances from the two infrared pictures of the camera, by a neural network (FoundationStereo, NVIDIA).

The camera's own chip compares small patches of the two pictures: that leaves holes and frayed edges. The network has
learned what rooms look like and gives a distance for every pixel, with sharp edges. Measured against the lidar, it is
not more exact beyond 1 m: the camera projects dots for its own images, these pictures are without. So it is a choice.
The result is kept next to the recording, as pictures in mm, because the pipeline reads it several times."""

import logging
from pathlib import Path
import time
from typing import Dict, Iterable, Iterator, Tuple

import cv2
import numpy as np

LOG = logging.getLogger('envrec.stereo')
# NVIDIA Open Model Agreement; the version is pinned
MODEL = ('nvidia/c-fast-foundationstereo', 'c71bfc0e017e140d41453d7da632cd5dd6208171',
         'onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx')
MULTIPLE = 32               # the sides of a picture for the network
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[None, :, None, None]
SPREAD = np.array([0.229, 0.224, 0.225], np.float32)[None, :, None, None]
JUMP = 1.0                  # pixels of disparity between neighbours: the edge of a thing
FURTHEST = 20.0             # m


def possible() -> bool:
    """Is the network's runtime installed (since the image has it, see Dockerfile)?"""
    try:
        import onnxruntime
        return 'CUDAExecutionProvider' in onnxruntime.get_available_providers()
    except ImportError:
        return False


class Stereo:
    def __init__(self, focal: float, baseline: float):
        """focal: in pixels, baseline: m between the two cameras."""
        import onnxruntime as ort
        from .models import one_file
        ort.preload_dlls()          # CUDA as torch brought it
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.net = ort.InferenceSession(one_file(*MODEL), options, providers=[
            ('CUDAExecutionProvider', {'arena_extend_strategy': 'kSameAsRequested',
                                       'cudnn_conv_algo_search': 'HEURISTIC'})])
        self.names = [i.name for i in self.net.get_inputs()]
        self.scale = focal * baseline

    def matched(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        h, w = left.shape
        pad = (0, -h % MULTIPLE, 0, -w % MULTIPLE)
        x = [(np.repeat(cv2.copyMakeBorder(g, *pad, cv2.BORDER_REPLICATE)[None, None].astype(np.float32) / 255,
                        3, 1) - MEAN) / SPREAD for g in (left, right)]
        return np.squeeze(self.net.run(None, dict(zip(self.names, x)))[0]).astype(np.float32)[:h, :w]

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """The distance of each pixel of the left picture in m, 0: unknown."""
        return self.scale * inverse(self.matched(left, right), self.scale / FURTHEST)


def inverse(d: np.ndarray, least: float) -> np.ndarray:
    """1 / disparity, 0 where it can't be right."""
    ok = d > least
    ok &= np.arange(d.shape[1])[None] - d >= 0          # else the right camera doesn't see it
    # between the edge of a thing and what is behind it there is nothing
    near, far = cv2.dilate(d, np.ones((3, 3), np.uint8)), cv2.erode(d, np.ones((3, 3), np.uint8))
    jump = near - far
    ok &= ~((jump > JUMP) & (d < near - 0.25 * jump) & (d > far + 0.25 * jump))
    return np.where(ok, 1 / np.maximum(d, 1e-3), 0).astype(np.float32)


class Kept:
    """The distances that were worked out already, in a folder."""

    def __init__(self, folder: Path):
        self.folder = folder

    def file(self, stamp: float) -> Path:
        return self.folder / f'{stamp:.6f}.png'

    def missing(self, stamps: Iterable[float]):
        return {t for t in stamps if not self.file(t).exists()}

    def work_out(self, pairs: Iterator[Tuple[float, np.ndarray, np.ndarray]], count: int, focal: float,
                 baseline: float):
        self.folder.mkdir(parents=True, exist_ok=True)
        LOG.info('Distances from %d pairs of infrared pictures (Fast-FoundationStereo). The start takes a minute',
                 count)
        net, begin = Stereo(focal, baseline), time.time()
        last = begin
        for k, (stamp, left, right) in enumerate(pairs):
            mm = np.round(net(left, right) * 1000).astype(np.uint16)
            new = self.folder / 'new.png'
            cv2.imwrite(str(new), mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            new.replace(self.file(stamp))       # complete or not there
            if time.time() - last > 10:
                last = time.time()
                LOG.info('  distances: pair %d of %d', k + 1, count)
        LOG.info('  done in %.1f min', (time.time() - begin) / 60)

    def read(self, stamp: float) -> np.ndarray:
        return cv2.imread(str(self.file(stamp)), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001
