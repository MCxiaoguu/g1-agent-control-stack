"""Rotate-in-place motion mode: rotates the robot by a given number of degrees."""

import math

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Joy
from std_msgs.msg import Header

from g1_motion_modes.base import MotionModeBase


class RotateInPlace(MotionModeBase):

    name = "rotate_in_place"
    description = "Rotate the robot in place by a specified number of degrees. Positive values rotate counter-clockwise, negative values rotate clockwise."
    parameter_schema = {
        "type": "object",
        "properties": {
            "degrees": {
                "type": "number",
                "description": "Number of degrees to rotate. Positive = counter-clockwise, negative = clockwise.",
            },
        },
        "required": ["degrees"],
    }
    tool_spec = {
        "name": "rotate_in_place",
        "description": "Rotate the robot in place by a specified number of degrees. Positive = counter-clockwise, negative = clockwise.",
        "input_schema": parameter_schema,
    }

    def __init__(self, node, config):
        super().__init__(node, config)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)

        qos = QoSProfile(depth=10)
        self._sub_joy = node.create_subscription(
            Joy, "/g1_nav2point/auto_joy", self._cb_joy, qos
        )
        self._latest_joy = None
        self._goal_reached = False
        self._active = False
        self._pub_goal = None

    def _cb_joy(self, msg: Joy):
        if not self._active:
            return
        self._latest_joy = msg
        if len(msg.axes) >= 3:
            if all(abs(msg.axes[i]) < 0.01 for i in range(3)) and not any(msg.buttons):
                self._goal_reached = True

    def is_available(self) -> bool:
        try:
            self._tf_buffer.lookup_transform("map", "pelvis", rclpy.time.Time())
            return True
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return False

    def activate(self, params: dict) -> bool:
        self._goal_reached = False
        self._latest_joy = None
        self._active = True

        degrees = float(params.get("degrees", 0.0))

        try:
            t = self._tf_buffer.lookup_transform("map", "pelvis", rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self._node.get_logger().error(f"TF lookup failed: {e}")
            self._active = False
            return False

        pos = t.transform.translation
        q = t.transform.rotation
        current_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        target_yaw = current_yaw + math.radians(degrees)

        goal = PoseStamped()
        goal.header = Header(
            stamp=self._node.get_clock().now().to_msg(),
            frame_id="map",
        )
        goal.pose.position.x = pos.x
        goal.pose.position.y = pos.y
        goal.pose.position.z = 0.0
        goal.pose.orientation.z = math.sin(target_yaw * 0.5)
        goal.pose.orientation.w = math.cos(target_yaw * 0.5)

        qos = QoSProfile(depth=1)
        self._pub_goal = self._node.create_publisher(PoseStamped, "/g1_nav2point/goal", qos)
        self._pub_goal.publish(goal)

        self._node.get_logger().info(
            f"RotateInPlace: {degrees:.0f}° (yaw {math.degrees(current_yaw):.0f}° → {math.degrees(target_yaw):.0f}°)"
        )
        return True

    def deactivate(self) -> None:
        self._active = False
        if self._pub_goal is not None:
            self._node.destroy_publisher(self._pub_goal)
            self._pub_goal = None
        self._latest_joy = None
        self._goal_reached = False

    def tick(self) -> dict | None:
        if self._latest_joy is None:
            return None
        msg = self._latest_joy
        if len(msg.axes) < 3:
            return None
        lx = float(msg.axes[0])
        ly = -float(msg.axes[1])
        rx = float(msg.axes[2])
        return {"lx": lx, "ly": ly, "rx": rx, "ry": 0.0}

    def is_finished(self) -> bool:
        return self._goal_reached
