"""Passes on some of the camera's infrared picture pairs, for the recording.

The PC can work out distances with sharper edges from the left and right picture, but only from two
pictures of the same moment. A throttle per topic would pick different ones, so this
node waits until both are there and passes on complete pairs only, `rate` per second. The pictures
are never deserialized, only the time in their header is read.
"""

import struct
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

WAITING = 6     # pictures whose partner has not come yet; older ones are lost


def stamp_of(raw: bytes) -> int:
    """Time in ns of a serialized message with a header (CDR: 4 bytes, then sec, nanosec)."""
    sec, nanosec = struct.unpack_from('<iI' if raw[1] & 1 else '>iI', raw, 4)
    return sec * 1_000_000_000 + nanosec


class Pairs:
    """Finds the pairs. offer() returns one when it is complete and due."""

    def __init__(self, rate: float):
        # like the throttle of the depth images: a little faster, or jitter would skip pictures
        self.gap = 1e9 / (rate * 1.15)
        self.waiting = {}
        self.last = None

    def offer(self, side: int, raw: bytes):
        stamp = stamp_of(raw)
        other = self.waiting.get(stamp)
        if other is None or other[0] == side:
            self.waiting[stamp] = (side, raw)
            while len(self.waiting) > WAITING:
                del self.waiting[next(iter(self.waiting))]
            return None
        del self.waiting[stamp]
        if self.last is not None and 0 <= stamp - self.last < self.gap:
            return None
        self.last = stamp
        return (raw, other[1]) if side == 0 else (other[1], raw)


class InfraredPairs(Node):
    def __init__(self):
        super().__init__('infrared_pairs')
        rate = float(self.declare_parameter('rate', 7.5).value)
        splitter = '/camera0/realsense_splitter_node/output/infra_'
        self.pairs = Pairs(rate)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.out = [self.create_publisher(Image, f'/env_reconstruction/infra{k}', 10)
                    for k in (1, 2)]
        for side in (0, 1):
            self.create_subscription(Image, f'{splitter}{side + 1}',
                                     lambda raw, side=side: self.on_image(side, raw), qos,
                                     raw=True)

    def on_image(self, side: int, raw: bytes):
        pair = self.pairs.offer(side, raw)
        if pair:
            for out, one in zip(self.out, pair):
                out.publish(one)


def main(args=None):
    rclpy.init(args=args)
    node = InfraredPairs()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0)


if __name__ == '__main__':
    main()
