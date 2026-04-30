#!/usr/bin/env python3
"""Projects a pixel coordinate + angle from the camera image into a 3D pose in the map frame."""

import math

import numpy as np
import rclpy
import tf2_geometry_msgs  # noqa: F401 — registers PointStamped/Vector3Stamped transforms
import tf2_ros
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3Stamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker


DEPTH_ENCODING_SCALES = {
    "16UC1": 0.001,
    "32FC1": 1.0,
    "mono16": 0.001,
}


class PixelToPose(Node):

    def __init__(self):
        super().__init__("pixel_to_pose")

        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("depth_image_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("command_topic", "/pixel_to_pose/command")
        self.declare_parameter("marker_topic", "/pixel_to_pose/marker")
        self.declare_parameter("goal_topic", "/g1_nav2point/goal")
        self.declare_parameter("target_frame", "map")
        self.declare_parameter("marker_arrow_length", 0.5)
        self.declare_parameter("marker_shaft_diameter", 0.08)
        self.declare_parameter("marker_head_diameter", 0.08)
        self.declare_parameter("tf_timeout_sec", 0.5)

        camera_info_topic = self.get_parameter("camera_info_topic").value
        depth_image_topic = self.get_parameter("depth_image_topic").value
        command_topic = self.get_parameter("command_topic").value
        marker_topic = self.get_parameter("marker_topic").value
        goal_topic = self.get_parameter("goal_topic").value
        self._target_frame = self.get_parameter("target_frame").value
        self._arrow_length = self.get_parameter("marker_arrow_length").value
        self._shaft_diam = self.get_parameter("marker_shaft_diameter").value
        self._head_diam = self.get_parameter("marker_head_diameter").value
        self._tf_timeout = self.get_parameter("tf_timeout_sec").value

        self._fx = self._fy = self._cx = self._cy = None
        self._camera_frame = None
        self._depth_image = None
        self._depth_scale = None

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        qos = QoSProfile(depth=1)
        sensor_qos = qos_profile_sensor_data

        self.create_subscription(CameraInfo, camera_info_topic, self._cb_camera_info, qos)
        self.create_subscription(Image, depth_image_topic, self._cb_depth, sensor_qos)
        self.create_subscription(Vector3Stamped, command_topic, self._cb_command, qos)
        self._pub_marker = self.create_publisher(Marker, marker_topic, QoSProfile(depth=10))
        self._pub_goal = self.create_publisher(PoseStamped, goal_topic, QoSProfile(depth=1))

        self._latest_marker = None
        self.create_timer(0.1, self._publish_marker)

        self.get_logger().info(
            f"PixelToPose: command={command_topic}, marker={marker_topic}, target_frame={self._target_frame}"
        )

    def _cb_camera_info(self, msg: CameraInfo):
        if self._fx is not None:
            return
        k = msg.k
        self._fx = k[0]
        self._fy = k[4]
        self._cx = k[2]
        self._cy = k[5]
        self._camera_frame = msg.header.frame_id
        self.get_logger().info(
            f"Camera intrinsics: fx={self._fx:.1f} fy={self._fy:.1f} cx={self._cx:.1f} cy={self._cy:.1f} "
            f"frame={self._camera_frame}"
        )

    def _cb_depth(self, msg: Image):
        encoding = msg.encoding
        if encoding not in DEPTH_ENCODING_SCALES:
            self.get_logger().warn(f"Unsupported depth encoding: {encoding}", throttle_duration_sec=5.0)
            return
        self._depth_scale = DEPTH_ENCODING_SCALES[encoding]
        dtype = np.float32 if encoding == "32FC1" else np.uint16
        self._depth_image = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.width)

    def _cb_command(self, msg: Vector3Stamped):
        u = int(msg.vector.x)
        v = int(msg.vector.y)
        angle_deg = msg.vector.z

        if self._fx is None:
            self.get_logger().warn("No camera intrinsics yet — ignoring command")
            return
        if self._depth_image is None:
            self.get_logger().warn("No depth image yet — ignoring command")
            return

        h, w = self._depth_image.shape[:2]
        if u < 0 or u >= w or v < 0 or v >= h:
            self.get_logger().warn(f"Pixel ({u}, {v}) out of bounds ({w}x{h})")
            return

        depth_raw = float(self._depth_image[v, u])
        if depth_raw == 0.0:
            self.get_logger().warn(f"No depth at pixel ({u}, {v})")
            return

        z = depth_raw * self._depth_scale
        x_cam = (u - self._cx) * z / self._fx
        y_cam = (v - self._cy) * z / self._fy

        timeout = Duration(seconds=self._tf_timeout)
        latest = rclpy.time.Time().to_msg()

        point_msg = PointStamped()
        point_msg.header = Header(stamp=latest, frame_id=self._camera_frame)
        point_msg.point.x = x_cam
        point_msg.point.y = y_cam
        point_msg.point.z = z

        angle_rad = math.radians(angle_deg)
        dir_msg = Vector3Stamped()
        dir_msg.header = Header(stamp=latest, frame_id=self._camera_frame)
        dir_msg.vector.x = math.sin(angle_rad)
        dir_msg.vector.y = -math.cos(angle_rad)
        dir_msg.vector.z = 0.0

        try:
            point_map = self._tf_buffer.transform(point_msg, self._target_frame, timeout=timeout)
            dir_map = self._tf_buffer.transform(dir_msg, self._target_frame, timeout=timeout)
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            return

        yaw = math.atan2(dir_map.vector.y, dir_map.vector.x)

        m = Marker()
        m.header.frame_id = self._target_frame
        m.ns = "pixel_to_pose"
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.position.x = point_map.point.x
        m.pose.position.y = point_map.point.y
        m.pose.position.z = 0.0
        m.pose.orientation.z = math.sin(yaw * 0.5)
        m.pose.orientation.w = math.cos(yaw * 0.5)
        m.scale.x = self._arrow_length
        m.scale.y = self._shaft_diam
        m.scale.z = self._head_diam
        m.color = ColorRGBA(r=0.0, g=1.0, b=0.3, a=0.9)
        self._latest_marker = m

        goal = PoseStamped()
        goal.header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self._target_frame)
        goal.pose.position.x = point_map.point.x
        goal.pose.position.y = point_map.point.y
        goal.pose.position.z = 0.0
        goal.pose.orientation.z = math.sin(yaw * 0.5)
        goal.pose.orientation.w = math.cos(yaw * 0.5)
        self._pub_goal.publish(goal)

        self.get_logger().info(
            f"Projected pixel ({u},{v}) angle={angle_deg:.0f}° → map ({point_map.point.x:.2f}, "
            f"{point_map.point.y:.2f}) yaw={math.degrees(yaw):.0f}°"
        )

    def _publish_marker(self):
        if self._latest_marker is None:
            m = Marker()
            m.header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self._target_frame)
            m.ns = "pixel_to_pose"
            m.id = 0
            m.action = Marker.DELETE
            self._pub_marker.publish(m)
            return
        self._latest_marker.header.stamp = self.get_clock().now().to_msg()
        self._pub_marker.publish(self._latest_marker)


def main(args=None):
    rclpy.init(args=args)
    node = PixelToPose()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
