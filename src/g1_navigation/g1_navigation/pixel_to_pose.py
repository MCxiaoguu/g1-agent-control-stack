#!/usr/bin/env python3
"""ROS service that projects a pixel coordinate into a 3D pose/point in the map frame."""

import math

import numpy as np
import rclpy
import tf2_geometry_msgs  # noqa: F401 — registers PointStamped/Vector3Stamped transforms
import tf2_ros
from g1_agent_msgs.srv import ProjectPixel
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3Stamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header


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
        self.declare_parameter("target_frame", "map")
        self.declare_parameter("tf_timeout_sec", 0.5)

        camera_info_topic = self.get_parameter("camera_info_topic").value
        depth_image_topic = self.get_parameter("depth_image_topic").value
        self._target_frame = self.get_parameter("target_frame").value
        self._tf_timeout = self.get_parameter("tf_timeout_sec").value

        self._fx = self._fy = self._cx = self._cy = None
        self._camera_frame = None
        self._depth_image = None
        self._depth_scale = None

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        qos = QoSProfile(depth=1)
        self.create_subscription(CameraInfo, camera_info_topic, self._cb_camera_info, qos)
        self.create_subscription(Image, depth_image_topic, self._cb_depth, qos_profile_sensor_data)
        self.create_service(ProjectPixel, "~/project_pixel", self._handle_project)

        self.get_logger().info(f"PixelToPose service ready: target_frame={self._target_frame}")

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

    def _handle_project(self, request, response):
        u = request.u
        v = request.v

        if self._fx is None:
            response.success = False
            response.message = "No camera intrinsics yet"
            return response
        if self._depth_image is None:
            response.success = False
            response.message = "No depth image yet"
            return response

        h, w = self._depth_image.shape[:2]
        if u < 0 or u >= w or v < 0 or v >= h:
            response.success = False
            response.message = f"Pixel ({u}, {v}) out of bounds ({w}x{h})"
            return response

        depth_raw = float(self._depth_image[v, u])
        if depth_raw == 0.0:
            response.success = False
            response.message = f"No depth at pixel ({u}, {v})"
            return response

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

        try:
            point_map = self._tf_buffer.transform(point_msg, self._target_frame, timeout=timeout)
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            response.success = False
            response.message = f"TF lookup failed: {e}"
            return response

        now = self.get_clock().now().to_msg()
        response.point.header = Header(stamp=now, frame_id=self._target_frame)
        response.point.point.x = point_map.point.x
        response.point.point.y = point_map.point.y
        response.point.point.z = point_map.point.z

        response.pose.header = Header(stamp=now, frame_id=self._target_frame)
        response.pose.pose.position.x = point_map.point.x
        response.pose.pose.position.y = point_map.point.y
        response.pose.pose.position.z = 0.0

        if request.has_angle:
            angle_rad = math.radians(request.angle_deg)
            dir_msg = Vector3Stamped()
            dir_msg.header = Header(stamp=latest, frame_id=self._camera_frame)
            dir_msg.vector.x = math.sin(angle_rad)
            dir_msg.vector.y = -math.cos(angle_rad)
            dir_msg.vector.z = 0.0
            try:
                dir_map = self._tf_buffer.transform(dir_msg, self._target_frame, timeout=timeout)
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
                response.success = False
                response.message = f"TF direction lookup failed: {e}"
                return response
            yaw = math.atan2(dir_map.vector.y, dir_map.vector.x)
            response.pose.pose.orientation.z = math.sin(yaw * 0.5)
            response.pose.pose.orientation.w = math.cos(yaw * 0.5)
        else:
            response.pose.pose.orientation.w = 1.0

        response.success = True
        response.message = "ok"
        self.get_logger().info(
            f"Projected pixel ({u},{v}) → map ({point_map.point.x:.2f}, {point_map.point.y:.2f})"
        )
        return response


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
