"""Navigate-to-point motion mode: projects pixel to map pose, sends to nav2point, relays Joy commands."""

import math
import time

from g1_agent_msgs.srv import ProjectPixel
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CameraInfo, Joy
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker

from g1_motion_modes.base import MotionModeBase


class NavigateToPoint(MotionModeBase):

    name = "navigate_to_point"
    description = "Navigate the robot to a point visible in the camera image. You MUST click on open floor space — NEVER on or near furniture, walls, or obstacles. Leave a gap (at least a body-width) between your click and any obstacle. If your goal is an object (e.g. a sofa), click on the floor IN FRONT of it, not on the object."
    parameter_schema = {
        "type": "object",
        "properties": {
            "x": {"type": "integer", "description": "Pixel x coordinate in camera image"},
            "y": {"type": "integer", "description": "Pixel y coordinate in camera image"},
            "angle": {"type": "number", "description": "Direction angle in degrees (0=up, clockwise). This is used for the angle of the pose you want to be in when you arrive at the point"},
        },
        "required": ["x", "y"],
    }
    tool_spec = {
        "name": "navigate_to_point",
        "description": "Navigate the robot to a point visible in the camera image. Specify pixel coordinates and the direction you want to face (using angle). ALWAYS click on open floor — never on objects. Leave a gap from any obstacle.",
        "input_schema": parameter_schema,
    }

    def __init__(self, node, config):
        super().__init__(node, config)
        qos = QoSProfile(depth=10)
        self._sub_joy = node.create_subscription(
            Joy, "/g1_nav2point/auto_joy", self._cb_joy, qos
        )
        self._latest_joy = None
        self._goal_reached = False
        self._active = False

        self._pub_goal = None
        self._pub_marker = None
        self._marker_timer = None
        self._goal_pose = None
        self._project_cb_group = MutuallyExclusiveCallbackGroup()
        self._project_client = node.create_client(
            ProjectPixel, "/pixel_to_pose/project_pixel",
            callback_group=self._project_cb_group,
        )

        # Detect the camera frame size from camera_info instead of hardcoding it, so Gemini's
        # 0-1000 normalized coords map onto the actual image at any resolution (real robot or
        # sim) with nothing to match by hand. Falls back to 512x384 until the first msg.
        self._img_w, self._img_h = 512, 384
        node.create_subscription(
            CameraInfo, "/camera/camera/color/camera_info", self._cb_camera_info, qos
        )

    def _cb_camera_info(self, msg: CameraInfo):
        if msg.width > 0 and msg.height > 0:
            self._img_w, self._img_h = int(msg.width), int(msg.height)

    def _cb_joy(self, msg: Joy):
        if not self._active:
            return
        self._latest_joy = msg
        if len(msg.axes) >= 3:
            if all(abs(msg.axes[i]) < 0.01 for i in range(3)) and not any(msg.buttons):
                self._goal_reached = True

    def is_available(self) -> bool:
        return self._project_client.service_is_ready()

    def activate(self, params: dict) -> bool:
        self._goal_reached = False
        self._latest_joy = None
        self._active = True

        x = int(params.get("x", 0))
        y = int(params.get("y", 0))
        has_angle = "angle" in params
        angle = float(params.get("angle", 0.0))

        # Map Gemini's 0-1000 normalized coords onto the ACTUAL camera image (from
        # camera_info), not a hardcoded resolution -> correct goal at any camera size.
        pixel_x = int(x / 1000 * self._img_w)
        pixel_y = int(y / 1000 * self._img_h)

        req = ProjectPixel.Request()
        req.u = pixel_x
        req.v = pixel_y
        req.angle_deg = angle
        req.has_angle = has_angle

        future = self._project_client.call_async(req)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)

        if not future.done() or future.result() is None:
            self._node.get_logger().error("ProjectPixel service call timed out")
            self._active = False
            return False

        result = future.result()
        if not result.success:
            self._node.get_logger().error(f"ProjectPixel failed: {result.message}")
            self._active = False
            return False

        self._goal_pose = result.pose

        qos = QoSProfile(depth=1)
        self._pub_goal = self._node.create_publisher(PoseStamped, "/g1_nav2point/goal", qos)
        self._pub_marker = self._node.create_publisher(Marker, "/pixel_to_pose/marker", QoSProfile(depth=10))
        self._pub_goal.publish(self._goal_pose)

        self._marker_timer = self._node.create_timer(0.1, self._publish_marker)

        self._node.get_logger().info(
            f"NavigateToPoint: goal at ({self._goal_pose.pose.position.x:.2f}, "
            f"{self._goal_pose.pose.position.y:.2f})"
        )
        return True

    def deactivate(self) -> None:
        self._active = False
        if self._marker_timer is not None:
            self._marker_timer.cancel()
            self._node.destroy_timer(self._marker_timer)
            self._marker_timer = None
        if self._pub_marker is not None:
            m = Marker()
            m.header = Header(stamp=self._node.get_clock().now().to_msg(), frame_id="map")
            m.ns = "pixel_to_pose"
            m.id = 0
            m.action = Marker.DELETE
            self._pub_marker.publish(m)
            self._node.destroy_publisher(self._pub_marker)
            self._pub_marker = None
        if self._pub_goal is not None:
            self._node.destroy_publisher(self._pub_goal)
            self._pub_goal = None
        self._goal_pose = None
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

    def _publish_marker(self):
        if self._goal_pose is None or self._pub_marker is None:
            return
        m = Marker()
        m.header = Header(stamp=self._node.get_clock().now().to_msg(), frame_id="map")
        m.ns = "pixel_to_pose"
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose = self._goal_pose.pose
        m.scale.x = 0.5
        m.scale.y = 0.08
        m.scale.z = 0.08
        m.color = ColorRGBA(r=0.0, g=1.0, b=0.3, a=0.9)
        self._pub_marker.publish(m)
