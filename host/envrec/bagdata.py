"""Turns a recording (rosbag2 mcap) into a training dataset of keyframes.

Output folder:
  images/00000.jpg   undistorted color keyframes (sharpest frame per stretch of motion)
  depth/00000.png    16 bit depth in mm, registered into the color camera, half its resolution
  frames.json        intrinsics of the undistorted images and per keyframe the robot's camera
                     pose (camera to fixed frame, OpenCV axes) from the recorded TF

The bag is read three times (TF and timestamps, color, depth), so no image is kept in memory
for long; a 10 minute recording has ~9000 color images.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from .geometry import TfBuffer, invert, rotation_angle

LOG = logging.getLogger('envrec.bag')

COLOR_TOPIC = '/camera0/color/image_raw/compressed'
COLOR_INFO = '/camera0/color/camera_info'
DEPTH_TOPICS = ('/env_reconstruction/depth', '/camera0/realsense_splitter_node/output/depth')
DEPTH_INFO = '/camera0/depth/camera_info'
MIN_GAP = 0.13  # s between the depth images that slam.py and fuse.py use: recordings have 5 or 15 Hz


def stamp_of(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def open_bag(bag: Path) -> AnyReader:
    return AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE))


def sharpness(jpeg: bytes) -> float:
    """Variance of the Laplacian on a quarter size grey image: low = motion blur."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img is None:
        return -1.0
    return float(cv2.Laplacian(img, cv2.CV_32F).var())


class Extractor:
    def __init__(self, bag: Path, out: Path, min_move: float = 0.12, min_turn_deg: float = 6.0,
                 max_frames: int = 500, window: float = 0.5, max_depth: float = 4.0):
        self.bag = bag
        self.out = out
        self.min_move = min_move
        self.min_turn = np.radians(min_turn_deg)
        self.max_frames = max_frames
        self.window = window
        self.max_depth = max_depth
        self.tf = TfBuffer()
        self.color_info = None
        self.depth_info = None
        self.color_frame = None
        self.depth_frame = None
        self.depth_topic = None
        self.color_stamps: List[float] = []
        self.depth_stamps: List[float] = []

    # ------------------------------------------------------------ pass 1: TF, infos, stamps

    def scan(self):
        with open_bag(self.bag) as reader:
            topics = {c.topic for c in reader.connections}
            self.depth_topic = next((t for t in DEPTH_TOPICS if t in topics), None)
            wanted = {'/tf', '/tf_static', COLOR_TOPIC, COLOR_INFO, DEPTH_INFO, self.depth_topic}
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
                elif conn.topic == COLOR_INFO and self.color_info is None:
                    self.color_info = reader.deserialize(raw, conn.msgtype)
                elif conn.topic == DEPTH_INFO and self.depth_info is None:
                    self.depth_info = reader.deserialize(raw, conn.msgtype)
        if self.color_info is None:
            raise RuntimeError(f'The recording has no {COLOR_INFO}')
        frames = self.tf.frames()
        self.fixed = 'map' if 'map' in frames else 'odom' if 'odom' in frames else None
        if self.fixed is None:
            raise RuntimeError(f'Neither map nor odom in TF (frames: {frames})')
        LOG.info('%d color images, %d depth images (%s), fixed frame %s, %d TF frames',
                 len(self.color_stamps), len(self.depth_stamps), self.depth_topic or 'none',
                 self.fixed, len(frames))

    # ------------------------------------------------------------ keyframe choice

    def camera_pose(self, frame: str, stamp: float) -> Optional[np.ndarray]:
        return self.tf.lookup(self.fixed, frame, stamp)

    def plan_keyframes(self):
        """Pose of every color image, then the motion thresholds, raised until at most
        max_frames keyframes are expected."""
        self.poses = [self.camera_pose(self.color_frame, s) for s in self.color_stamps]
        valid = sum(p is not None for p in self.poses)
        LOG.info('%d of %d color images have a camera pose', valid, len(self.poses))
        if valid < 10:
            raise RuntimeError('Almost no color image has a pose in TF: was Navigation running?')
        scale = 1.0
        for _ in range(30):
            n = self._count(scale)
            if n <= self.max_frames:
                break
            scale *= 1.15
        self.scale = scale
        LOG.info('Keyframe every %.2f m or %.1f deg (about %d keyframes)',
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

    # ------------------------------------------------------------ pass 2: color

    def undistortion(self):
        info = self.color_info
        K = np.array(info.k, float).reshape(3, 3)
        D = np.array(info.d, float)
        w, h = info.width, info.height
        if D.size and np.any(np.abs(D) > 1e-9):
            # alpha 0 zooms in until every pixel shows the scene: black borders would be trained
            # into the model as dark lines
            K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
            self.maps = cv2.initUndistortRectifyMap(K, D, None, K_new, (w, h), cv2.CV_32FC1)
            K = K_new
        else:
            self.maps = None
        self.K = K
        self.size = (w, h)

    def extract_color(self):
        (self.out / 'images').mkdir(parents=True, exist_ok=True)
        self.undistortion()
        self.keyframes: List[Dict] = []
        last_pose = None
        window_end = None
        best = None  # (sharpness, index, jpeg bytes)
        index_by_stamp = {s: i for i, s in enumerate(self.color_stamps)}

        def commit():
            score, i, jpeg = best
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if self.maps is not None:
                img = cv2.remap(img, *self.maps, cv2.INTER_LINEAR)
            name = f'{len(self.keyframes):05d}'
            cv2.imwrite(str(self.out / 'images' / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.keyframes.append({'name': name, 'stamp': self.color_stamps[i], 'sharpness': score,
                                   'T': self.poses[i]})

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
        scores = np.array([k['sharpness'] for k in self.keyframes])
        LOG.info('%d keyframes, sharpness median %.0f (min %.0f)', len(self.keyframes),
                 np.median(scores) if len(scores) else 0, scores.min() if len(scores) else 0)

    # ------------------------------------------------------------ pass 3: depth

    def extract_depth(self, max_dt: float = 0.12):
        if not self.depth_topic or self.depth_info is None or not self.depth_stamps:
            LOG.warning('No depth images: training from color only')
            return
        (self.out / 'depth').mkdir(parents=True, exist_ok=True)
        stamps = np.array(self.depth_stamps)
        wanted: Dict[float, List[Dict]] = {}
        for kf in self.keyframes:
            j = int(np.argmin(np.abs(stamps - kf['stamp'])))
            if abs(stamps[j] - kf['stamp']) <= max_dt:
                wanted.setdefault(stamps[j], []).append(kf)
        Kd = np.array(self.depth_info.k, float).reshape(3, 3)
        w, h = self.size
        self.depth_size = (w // 2, h // 2)
        K_half = self.K.copy()
        K_half[:2] *= 0.5
        found = 0
        with open_bag(self.bag) as reader:
            conns = [c for c in reader.connections if c.topic == self.depth_topic]
            for conn, _t, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                kfs = wanted.get(stamp_of(msg))
                if not kfs:
                    continue
                depth = self.decode_depth(msg)
                if depth is None:
                    continue
                T_depth = self.camera_pose(msg.header.frame_id, stamp_of(msg))
                for kf in kfs:
                    if T_depth is None:
                        continue
                    # depth camera -> color camera, with the motion between both stamps
                    T_c_d = invert(kf['T']) @ T_depth
                    reg = register_depth(depth, Kd, T_c_d, K_half, self.depth_size, self.max_depth)
                    cv2.imwrite(str(self.out / 'depth' / f'{kf["name"]}.png'),
                                np.round(reg * 1000).astype(np.uint16))
                    kf['depth'] = f'{kf["name"]}.png'
                    found += 1
        LOG.info('Depth for %d of %d keyframes', found, len(self.keyframes))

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

    # ------------------------------------------------------------ all

    def run(self) -> Path:
        self.scan()
        self.plan_keyframes()
        self.extract_color()
        self.extract_depth()
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        meta = {
            'fixed_frame': self.fixed,
            'camera': {'width': self.size[0], 'height': self.size[1],
                       'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy},
            'depth_size': list(getattr(self, 'depth_size', ())) or None,
            'depth_scale': 0.001,
            'frames': [{'name': k['name'], 'stamp': k['stamp'], 'sharpness': k['sharpness'],
                        'depth': k.get('depth'), 'T_world_cam': k['T'].tolist()}
                       for k in self.keyframes],
        }
        (self.out / 'frames.json').write_text(json.dumps(meta, indent=1))
        return self.out / 'frames.json'


def register_depth(depth: np.ndarray, Kd: np.ndarray, T_c_d: np.ndarray, Kc: np.ndarray,
                   size, max_depth: float) -> np.ndarray:
    """Reprojects a depth image into another (color) camera; the nearest point wins per pixel.
    Returns metres, 0 = no measurement."""
    h, w = depth.shape
    v, u = np.nonzero((depth > 0.15) & (depth < max_depth))
    z = depth[v, u]
    x = (u - Kd[0, 2]) / Kd[0, 0] * z
    y = (v - Kd[1, 2]) / Kd[1, 1] * z
    p = T_c_d[:3, :3] @ np.stack([x, y, z]) + T_c_d[:3, 3:4]
    zc = p[2]
    ok = zc > 0.1
    uc = np.round(Kc[0, 0] * p[0, ok] / zc[ok] + Kc[0, 2]).astype(np.int64)
    vc = np.round(Kc[1, 1] * p[1, ok] / zc[ok] + Kc[1, 2]).astype(np.int64)
    zc = zc[ok]
    W, H = size
    inside = (uc >= 0) & (uc < W) & (vc >= 0) & (vc < H)
    uc, vc, zc = uc[inside], vc[inside], zc[inside]
    out = np.full(H * W, np.inf, np.float32)
    np.minimum.at(out, vc * W + uc, zc.astype(np.float32))
    out = out.reshape(H, W)
    # The depth camera sees wider than the color camera, so its pixels land with 1 px gaps:
    # fill those with the nearest neighbour (3x3 minimum), larger holes stay empty
    near = cv2.erode(out, np.ones((3, 3), np.uint8))
    out = np.where(np.isinf(out), near, out)
    out[~(out < max_depth + 1)] = 0  # inf, and FLT_MAX that erode pads the border with
    return out
