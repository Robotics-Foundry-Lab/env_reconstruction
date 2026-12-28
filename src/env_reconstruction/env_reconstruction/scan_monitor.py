"""Watches a running scan recording and reports it in the container log.

The recording itself is `ros2 bag record` (entrypoint.sh). This node only listens to the small
camera_info topics, which come with every image, and every few seconds logs the image rates and
resolution, the size of the bag and the free disk space. It warns when the camera sends nothing
or only 640x480 color, writes the color profile into recording.json for the web UI, and exits
with code 3 when the disk gets too full, which makes entrypoint.sh close the bag.

It also stores the trajectory of slam_toolbox with all loop closures applied to the past: the pose
graph (corrected x, y of every scan so far) and the time and live pose of each scan. TF alone only
has the correction that was valid at each moment. Both go into the bag as one JSON message on
/env_reconstruction/slam_trajectory every few seconds; the last one counts.
"""

import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

from geometry_msgs.msg import PoseWithCovarianceStamped
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

DISK_FULL_EXIT = 3


class Stream:
    def __init__(self):
        self.count = 0
        self.total = 0
        self.width = 0
        self.height = 0
        self.last = None

    def __call__(self, msg):
        self.count += 1
        self.total += 1
        if isinstance(msg, CameraInfo):
            self.width, self.height = msg.width, msg.height
        self.last = time.monotonic()

    def take_rate(self, period: float) -> float:
        rate = self.count / period
        self.count = 0
        return rate


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


class ScanMonitor(Node):
    def __init__(self):
        super().__init__('scan_monitor')
        self.dir = Path(self.declare_parameter('recording_dir', '').value)
        number = ParameterDescriptor(dynamic_typing=True)  # 10 and 10.0 from the command line
        self.min_free = float(self.declare_parameter('min_free_gb', 10.0, number).value) * 1e9
        self.period = float(self.declare_parameter('period', 10.0, number).value)
        color_topic = self.declare_parameter('color_info', '/camera0/color/camera_info').value
        depth_info = self.declare_parameter('depth_info', '/camera0/depth/camera_info').value
        # the throttled depth images that are recorded; raw=True: counted, never deserialized
        depth_topic = self.declare_parameter('depth_topic', '/env_reconstruction/depth').value
        self.depth_rate = float(self.declare_parameter('depth_rate', 7.5, number).value)
        self.color, self.depth, self.pairs = Stream(), Stream(), Stream()
        self.depth_info = Stream()
        # sensor data QoS (best effort) also receives from reliable publishers
        self.create_subscription(CameraInfo, color_topic, self.color, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, depth_info, self.depth_info, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self.depth, qos_profile_sensor_data, raw=True)
        self.infrared = bool(self.declare_parameter('infrared', False).value)
        if self.infrared:       # only complete pairs are passed on, so one of the two is enough
            self.create_subscription(Image, '/env_reconstruction/infra2', self.pairs,
                                     qos_profile_sensor_data, raw=True)
        # The graph comes 10 times a second and grows with the map: only the newest is kept, and it
        # is decoded only when it is stored
        self.graph = None
        self.scans = []  # [stamp, x, y, yaw] of every scan slam_toolbox added, before corrections
        self.create_subscription(MarkerArray, '/slam_toolbox/graph_visualization', self.on_graph,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE),
                                 raw=True)
        self.create_subscription(PoseWithCovarianceStamped, '/pose', self.on_pose, 50)
        self.trajectory = self.create_publisher(String, '/env_reconstruction/slam_trajectory', 1)
        self.create_timer(3.0, self.store_trajectory)
        self.started = time.monotonic()
        self.last_tick = self.started
        self.last_size = 0
        self.profile_written = None
        self.exit_code = 0
        self.create_timer(self.period, self.tick)
        self.get_logger().info(f'Recording to {self.dir}')

    def on_graph(self, raw):
        self.graph = raw

    def on_pose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.scans.append([msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                           round(p.x, 4), round(p.y, 4), round(2 * math.atan2(q.z, q.w), 5)])

    def store_trajectory(self):
        if self.graph is None or not self.scans:
            return
        markers = deserialize_message(self.graph, MarkerArray).markers
        nodes = [[m.id, round(m.pose.position.x, 4), round(m.pose.position.y, 4)] for m in markers
                 if m.ns == 'slam_toolbox' and m.action == m.ADD]
        self.trajectory.publish(String(data=json.dumps(
            {'nodes': nodes, 'scans': self.scans}, separators=(',', ':'))))

    def tick(self):
        now = time.monotonic()
        period = now - self.last_tick
        self.last_tick = now
        color_rate = self.color.take_rate(period)
        depth_rate = self.depth.take_rate(period)
        pair_rate = self.pairs.take_rate(period)
        self.depth_info.count = 0
        self.depth.width, self.depth.height = self.depth_info.width, self.depth_info.height
        size = dir_size(self.dir)
        speed = (size - self.last_size) / period
        self.last_size = size
        free = shutil.disk_usage(self.dir).free

        self.get_logger().info(
            f'color {self.color.width}x{self.color.height} {color_rate:4.1f} Hz | '
            f'depth {self.depth.width}x{self.depth.height} {depth_rate:4.1f} Hz | '
            + (f'infrared pairs {pair_rate:4.1f} Hz | ' if self.infrared else '') +
            f'bag {size / 1e9:.2f} GB (+{speed / 1e6:.1f} MB/s) | {free / 1e9:.0f} GB free')

        if self.graph and self.scans:
            self.get_logger().info(f'SLAM path: {len(self.scans)} scans')
        elif now - self.started > 15:
            self.get_logger().warn('No pose graph from slam_toolbox: is Lidar SLAM on? The loop '
                                   'closed path will be missing.')

        if not self.color.total and now - self.started > 15:
            self.get_logger().warn('No camera images yet: is Navigation running?')
        elif self.color.total and color_rate == 0:
            self.get_logger().warn('The camera stopped sending images.')
        if self.color.total and not self.depth.total and now - self.started > 15:
            self.get_logger().warn('No depth images from the RealSense splitter: without '
                                   'them no 3D model can be built.')
        elif self.depth.total and depth_rate < 0.7 * self.depth_rate and now - self.started > 25:
            self.get_logger().warn(
                f'Only {depth_rate:.1f} of {self.depth_rate:.1f} depth images per second arrive: '
                'the model will have gaps. Drive slower, or stop other features.')
        if self.infrared and not self.pairs.total and now - self.started > 15:
            self.get_logger().warn('No infrared pictures from the RealSense splitter: the PC '
                                   'can only use the distances of the camera.')
        if self.color.width and self.color.width < 1280:
            self.get_logger().warn(
                f'Color is only {self.color.width}x{self.color.height}: set "Camera color '
                'resolution" of Navigation to 1280x720 for sharper models.')
        if self.color.width and color_rate > 0:
            self.write_profile(f'{self.color.width}x{self.color.height}x{round(color_rate)}')

        if free < self.min_free:
            self.get_logger().error(
                f'Only {free / 1e9:.1f} GB free on the disk: stopping the recording.')
            self.exit_code = DISK_FULL_EXIT
            raise SystemExit

    def write_profile(self, profile: str):
        """Shown in the web UI next to the recording. Written once the rate is stable."""
        if profile == self.profile_written:
            return
        path = self.dir / 'recording.json'
        try:
            info = json.loads(path.read_text())
        except (OSError, ValueError):
            info = {}
        info['color_profile'] = profile
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(path)
        self.profile_written = profile


def main(args=None):
    rclpy.init(args=args)
    node = ScanMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():  # a stop during the wait raises RCLError: only then harmless
            raise
    code = node.exit_code
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
