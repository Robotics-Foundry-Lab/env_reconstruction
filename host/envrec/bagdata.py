"""Reads a recording (rosbag2 mcap): TF, depth images and the sharpest photos.

The bag is read once per kind of data, so a long recording doesn't have to fit into memory.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

from . import stereo
from .geometry import rotation_angle, TfBuffer, visited

LOG = logging.getLogger('envrec.bag')

COLOR_TOPIC = '/camera0/color/image_raw/compressed'
COLOR_INFO = '/camera0/color/camera_info'
DEPTH_TOPICS = ('/env_reconstruction/depth', '/camera0/realsense_splitter_node/output/depth')
DEPTH_INFO = '/camera0/depth/camera_info'
# the two infrared pictures of the camera, left and right, taken without its dot pattern
INFRARED = (('/env_reconstruction/infra1', '/env_reconstruction/infra2'),
            ('/camera0/realsense_splitter_node/output/infra_1', '/camera0/realsense_splitter_node/output/infra_2'))
INFRARED_INFO = ('/camera0/infra1/camera_info', '/camera0/infra2/camera_info')
PHOTOS_PER_SQUARE = 40    # for each 2 m x 2 m that the camera was in
MIN_GAP = 0.115  # s between the depth images that are used: at most every 4th of the camera's 30 Hz


def stamp_of(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def nearer(depth, error: float):
    """Distances without the error of a stereo camera, which grows with their square: it measures
    error * z^2 too far. See refine.py, which finds it."""
    return depth / (1 + error * depth) if error else depth


def open_bag(bag: Path) -> AnyReader:
    return AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE))


def sharpness(jpeg: bytes) -> float:
    """Variance of the Laplacian on a quarter size grey image: low = motion blur."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img is None:
        return -1.0
    return float(cv2.Laplacian(img, cv2.CV_32F).var())


def open_recording(bag: Path, **options):
    """The recording in this bag folder, or the merged ones if merge.json lies next to it."""
    if (bag.parent / 'merge.json').exists():
        from .merge import Merged
        return Merged(bag.parent, **options)
    return Recording(bag, **options)


def distances_of(model: Path) -> str:
    """Which distances this model was built with, see Recording."""
    try:
        return json.loads((model / 'camera.json').read_text()).get('distances', 'camera')
    except (OSError, ValueError):
        return 'camera'


class Recording:
    def __init__(self, bag: Path, min_move: float = 0.12, min_turn_deg: float = 6.0,
                 max_photos: Optional[int] = None, window: float = 0.5,
                 distances: str = 'camera'):
        """distances: 'camera' (measured by the camera itself) or 'infrared' (worked out here from its two
        infrared pictures, see stereo.py)."""
        self.bag = bag
        self.distances = distances
        self.baseline = 0.0         # m between the two infrared cameras
        self.infrared = None
        self.kept = stereo.Kept(bag.parent / 'infrared')
        self.min_move = min_move
        self.min_turn = np.radians(min_turn_deg)
        self.max_photos = max_photos
        self.window = window
        self.depth_error = 0.0      # 1/m, see nearer()
        self.tf = TfBuffer()
        self.color_info = None
        self.depth_info = None
        self.color_frame = None
        self.depth_frame = None
        self.depth_topic = None
        self.color_stamps: List[float] = []
        self.depth_stamps: List[float] = []
        self.scan()

    def scan(self):
        with open_bag(self.bag) as reader:
            topics = {c.topic for c in reader.connections}
            self.depth_topic = next((t for t in DEPTH_TOPICS if t in topics), None)
            self.infrared = next((pair for pair in INFRARED if topics.issuperset(pair + INFRARED_INFO)), None)
            wanted = {'/tf', '/tf_static', COLOR_TOPIC, COLOR_INFO, DEPTH_INFO, self.depth_topic}
            if self.distances != 'infrared':
                self.infrared = None            # not needed: don't read them
            elif self.infrared:
                wanted |= {*self.infrared, *INFRARED_INFO}
            left, right, infos = [], set(), {}
            infrared_frame = None
            conns = [c for c in reader.connections if c.topic in wanted]
            if not any(c.topic == COLOR_TOPIC for c in conns):
                raise RuntimeError(f'The recording has no {COLOR_TOPIC}')
            for conn, _t, raw in reader.messages(connections=conns):
                if conn.topic in ('/tf', '/tf_static'):
                    self.tf.add(reader.deserialize(raw, conn.msgtype), conn.topic == '/tf_static')
                elif conn.topic == COLOR_TOPIC:
                    msg = reader.deserialize(raw, conn.msgtype)
                    self.color_stamps.append(stamp_of(msg))
                    self.color_frame = self.color_frame or msg.header.frame_id
                elif conn.topic == self.depth_topic:
                    # header only: skip deserializing 600 kB of pixels per image
                    msg = reader.deserialize(raw, conn.msgtype)
                    self.depth_stamps.append(stamp_of(msg))
                    self.depth_frame = self.depth_frame or msg.header.frame_id
                elif self.infrared and conn.topic == self.infrared[0]:
                    msg = reader.deserialize(raw, conn.msgtype)
                    left.append(stamp_of(msg))
                    infrared_frame = infrared_frame or msg.header.frame_id
                elif self.infrared and conn.topic == self.infrared[1]:
                    right.add(stamp_of(reader.deserialize(raw, conn.msgtype)))
                elif conn.topic in INFRARED_INFO:
                    if conn.topic not in infos:
                        infos[conn.topic] = reader.deserialize(raw, conn.msgtype)
                elif conn.topic == COLOR_INFO and self.color_info is None:
                    self.color_info = reader.deserialize(raw, conn.msgtype)
                elif conn.topic == DEPTH_INFO and self.depth_info is None:
                    self.depth_info = reader.deserialize(raw, conn.msgtype)
        if self.color_info is None:
            raise RuntimeError(f'The recording has no {COLOR_INFO}')
        pairs = [t for t in left if t in right]
        if self.distances == 'infrared':
            self.use_infrared(pairs, infos, infrared_frame)
        if self.depth_info is None or not self.depth_stamps:
            raise RuntimeError('The recording has no depth images')
        frames = self.tf.frames()
        self.fixed = 'map' if 'map' in frames else 'odom' if 'odom' in frames else None
        if self.fixed is None:
            raise RuntimeError(f'Neither map nor odom in TF (frames: {frames})')
        LOG.info('%d color images, %d depth images (%s), fixed frame %s, %d TF frames',
                 len(self.color_stamps), len(self.depth_stamps),
                 'from infrared pictures' if self.distances == 'infrared' else self.depth_topic,
                 self.fixed, len(frames))
        self.undistortion()

    def use_infrared(self, pairs: List[float], infos: Dict, frame: Optional[str]):
        """The pairs of infrared pictures instead of the depth images."""
        if len(pairs) < 10 or len(infos) < 2 or frame not in self.tf.frames():
            raise SystemExit('This recording has no infrared pictures: use the distances of the camera')
        if not stereo.possible():
            raise SystemExit('The Docker image is too old for distances from the infrared pictures: '
                             'run ./envrec.sh setup')
        one, two = [infos[t] for t in INFRARED_INFO]
        self.baseline = -two.p[3] / two.p[0]
        if self.baseline < 0.01:
            raise SystemExit('The recording does not say how far apart the two infrared cameras are')
        self.depth_info, self.depth_stamps, self.depth_frame = one, pairs, frame

    def camera_pose(self, frame: str, stamp: float) -> Optional[np.ndarray]:
        T = self.tf.lookup(self.fixed, frame, stamp)
        if T is None and self.fixed != 'odom':
            # the SLAM says nothing for some seconds, often at the start: its last or next correction holds
            odom, shift = self.tf.lookup('odom', frame, stamp), self.tf.nearest('odom', self.fixed, stamp)
            T = None if odom is None or shift is None else shift @ odom
        return T

    def undistortion(self):
        info = self.color_info
        K = np.array(info.k, float).reshape(3, 3)
        D = np.array(info.d, float)
        w, h = info.width, info.height
        if D.size and np.any(np.abs(D) > 1e-9):
            # alpha 0 zooms in until every pixel shows the scene, without black borders
            K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
            self.maps = cv2.initUndistortRectifyMap(K, D, None, K_new, (w, h), cv2.CV_32FC1)
            K = K_new
        else:
            self.maps = None
        self.K = K
        self.size = (w, h)

    def nodes(self, only=None) -> List[Dict]:
        """One entry per used depth image: time, pose in odom and (live) in map, turning speed.
        only: the times of those that were used before, in place of a new choice."""
        out = []
        for t in sorted(self.depth_stamps if only is None else set(only).intersection(self.depth_stamps)):
            if only is None and out and t - out[-1]['stamp'] < MIN_GAP:
                continue
            odom = self.tf.lookup('odom', self.depth_frame, t)
            live = self.camera_pose(self.depth_frame, t)
            if odom is None or live is None:
                continue
            a = self.tf.lookup('odom', self.depth_frame, t - 0.05)
            b = self.tf.lookup('odom', self.depth_frame, t + 0.05)
            speed = 0.0 if a is None or b is None else \
                np.degrees(rotation_angle(a[:3, :3].T @ b[:3, :3])) / 0.1
            out.append({'stamp': t, 'odom': odom, 'live': live, 'speed': speed})
        return out

    def depth_images(self, stamps) -> Iterator[Tuple[float, np.ndarray]]:
        """(time, metres [H,W]) of the wanted depth images."""
        wanted = set(stamps)
        if self.distances == 'infrared':
            if self.kept.missing(wanted):       # all at once: the network needs a while to start
                todo = self.kept.missing(wanted | {n['stamp'] for n in self.nodes()})
                self.kept.work_out(self.infrared_pairs(todo), len(todo), self.depth_info.k[0], self.baseline)
            for stamp in sorted(wanted):
                yield stamp, nearer(self.kept.read(stamp), self.depth_error)
            return
        with open_bag(self.bag) as reader:
            conns = [c for c in reader.connections if c.topic == self.depth_topic]
            for conn, _t, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                if stamp_of(msg) in wanted:
                    depth = self.decode_depth(msg)
                    if depth is not None:
                        yield stamp_of(msg), nearer(depth, self.depth_error)

    def infrared_pairs(self, stamps) -> Iterator[Tuple[float, np.ndarray, np.ndarray]]:
        """(time, left, right) of these pictures, grey. The two of a pair may lie apart in the bag."""
        waiting: Dict[float, Dict[str, np.ndarray]] = {}
        with open_bag(self.bag) as reader:
            conns = [c for c in reader.connections if c.topic in self.infrared]
            for conn, _t, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                stamp = stamp_of(msg)
                if stamp not in stamps:
                    continue
                pair = waiting.setdefault(stamp, {})
                pair[conn.topic] = np.array(msg.data, np.uint8).reshape(msg.height, -1)[:, :msg.width]
                if len(pair) == 2:
                    del waiting[stamp]
                    yield stamp, pair[self.infrared[0]], pair[self.infrared[1]]

    @staticmethod
    def decode_depth(msg) -> Optional[np.ndarray]:
        """sensor_msgs/Image 16UC1 (mm) or 32FC1 (m) -> metres, float32."""
        data = np.frombuffer(bytes(msg.data), np.uint8)
        if msg.encoding in ('16UC1', 'mono16'):
            d = data.view('>u2' if msg.is_bigendian else '<u2').reshape(msg.height, -1)[:, :msg.width]
            return d.astype(np.float32) * 0.001
        if msg.encoding == '32FC1':
            d = data.view('>f4' if msg.is_bigendian else '<f4').reshape(msg.height, -1)[:, :msg.width]
            return np.nan_to_num(d.astype(np.float32), nan=0.0, posinf=0.0)
        LOG.warning('Unsupported depth encoding %s', msg.encoding)
        return None

    def plan_photos(self):
        """Pose of every color image, then the motion thresholds, raised until at most
        max_photos photos are expected (default: depends on the size of the area)."""
        self.poses = [self.camera_pose(self.color_frame, s) for s in self.color_stamps]
        valid = sum(p is not None for p in self.poses)
        LOG.info('%d of %d color images have a camera pose', valid, len(self.poses))
        if valid < 10:
            raise RuntimeError('Almost no color image has a pose in TF: was Navigation running?')
        # 500 are enough for a flat, a larger area needs more
        most = self.max_photos or max(500, PHOTOS_PER_SQUARE * visited(
            [p for p in self.poses if p is not None]))
        scale = 1.0
        for _ in range(30):
            n = self._count(scale)
            if n <= most:
                break
            scale *= 1.15
        self.scale = scale
        LOG.info('Photo every %.2f m or %.1f deg (about %d photos)',
                 self.min_move * scale, np.degrees(self.min_turn * scale), n)

    def _count(self, scale: float) -> int:
        last, n = None, 0
        for T in self.poses:
            if T is None:
                continue
            if last is None or self._moved(last, T, scale):
                last, n = T, n + 1
        return n

    def _moved(self, a: np.ndarray, b: np.ndarray, scale: float) -> bool:
        return (np.linalg.norm(a[:3, 3] - b[:3, 3]) >= self.min_move * scale
                or rotation_angle(a[:3, :3].T @ b[:3, :3]) >= self.min_turn * scale)

    def photos(self) -> List[Dict]:
        """The sharpest photo per stretch of motion: time, sharpness, JPEG."""
        self.plan_photos()
        photos: List[Dict] = []
        last_pose = None
        window_end = None
        best = None  # (sharpness, index, jpeg bytes)
        index_by_stamp = {s: i for i, s in enumerate(self.color_stamps)}

        def commit():
            score, i, jpeg = best
            photos.append({'stamp': self.color_stamps[i], 'sharpness': score, 'jpeg': jpeg})

        with open_bag(self.bag) as reader:
            conns = [c for c in reader.connections if c.topic == COLOR_TOPIC]
            for conn, _t, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                i = index_by_stamp.get(stamp_of(msg))
                if i is None or self.poses[i] is None:
                    continue
                stamp, pose = self.color_stamps[i], self.poses[i]
                if window_end is None:
                    if last_pose is not None and not self._moved(last_pose, pose, self.scale):
                        continue
                    window_end = stamp + self.window
                    best = None
                if stamp <= window_end:
                    jpeg = bytes(msg.data)
                    score = sharpness(jpeg)
                    if best is None or score > best[0]:
                        best = (score, i, jpeg)
                    continue
                commit()
                last_pose = self.poses[best[1]]
                window_end = None
                # this image may already start the next window
                if self._moved(last_pose, pose, self.scale):
                    window_end = stamp + self.window
                    jpeg = bytes(msg.data)
                    best = (sharpness(jpeg), i, jpeg)
            if window_end is not None and best is not None:
                commit()
        scores = np.array([k['sharpness'] for k in photos])
        LOG.info('%d photos chosen, sharpness median %.0f (min %.0f)', len(photos),
                 np.median(scores) if len(scores) else 0, scores.min() if len(scores) else 0)
        return photos

    def decode_photo(self, jpeg: bytes) -> np.ndarray:
        """Undistorted RGB image."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if self.maps is not None:
            img = cv2.remap(img, *self.maps, cv2.INTER_LINEAR)
        return img[..., ::-1].copy()
