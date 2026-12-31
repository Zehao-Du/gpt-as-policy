"""Right-arm ROS control copied and adapted from yincheng's simple_controller.py."""

import threading
import time

import numpy as np


class ROSRightArm:
    """Read Piper feedback and publish seven absolute right-arm positions."""

    def __init__(self, node, feedback_topic, command_topic, qos, *, max_age):
        from sensor_msgs.msg import JointState

        self.node = node
        self.feedback_topic = feedback_topic
        self.command_topic = command_topic
        self.max_age = max_age
        self.lock = threading.Lock()
        self.latest = None
        self._subscription = node.create_subscription(JointState, feedback_topic,
                                                       self.receive, qos)
        self._publisher = node.create_publisher(JointState, command_topic, 10)

    def receive(self, message):
        positions = np.asarray(message.position, dtype=np.float64)
        if positions.size < 7 or not np.isfinite(positions[:7]).all():
            self.node.get_logger().warning("Invalid right-arm feedback")
            return
        with self.lock:
            self.latest = positions[:7].copy(), time.monotonic()

    def read(self):
        with self.lock:
            sample = self.latest
        if sample is None:
            return None
        positions, received_at = sample
        if time.monotonic() - received_at > self.max_age:
            raise RuntimeError(f"Stale right-arm feedback on {self.feedback_topic}")
        return positions.copy()

    def publish(self, positions):
        from sensor_msgs.msg import JointState

        positions = np.asarray(positions, dtype=np.float64)
        if positions.shape != (7,) or not np.isfinite(positions).all():
            raise ValueError("Expected seven finite right-arm positions")
        if not 0 <= positions[6] <= 0.1:
            raise ValueError("Gripper opening must be within 0 to 0.1 m")
        if self.read() is None:
            raise RuntimeError("Right-arm feedback missing")
        if self._publisher.get_subscription_count() < 1:
            raise RuntimeError(f"No subscriber on {self.command_topic}")
        message = JointState()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.name = [f"joint{i}" for i in range(7)]
        message.position = [float(value) for value in positions]
        self._publisher.publish(message)
