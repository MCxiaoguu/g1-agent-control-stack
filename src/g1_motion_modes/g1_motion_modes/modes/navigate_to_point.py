"""Navigate-to-point motion mode: projects pixel to map pose, plans path via dijkstra, follows path with pure pursuit."""

import math
import time

from g1_agent_msgs.srv import ProjectPixel
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker

from g1_motion_modes.base import NOOP_ACTION, MotionModeBase


def _yaw_from_quat(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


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

    # Path-following parameters (same defaults as the old nav2point node)
    _LOOKAHEAD = 0.5
    _GOAL_TOLERANCE = 0.50
    _GOAL_YAW_TOLERANCE = 0.7854
    _EXP_GAIN = 0.8
    _VX_LIMIT = 0.6
    _VY_LIMIT = 0.6

    # SONIC integrates commanded wz into a facing-angle target (gamepad
    # semantics) and the gait chases that target with ~1s of lag, so a
    # proportional wz controller overshoots through the integrator and
    # limit-cycles (the robot spins past the goal heading forever). Use
    # bang-bang with an early cutoff (lead) and hysteresis instead: command
    # a fixed wz while the error is large, stop early and let the gait
    # finish the turn, and don't re-engage until the error grows back.
    _WZ_CMD = 0.4
    _YAW_LEAD = math.radians(18.0)
    _YAW_START = math.radians(30.0)

    def __init__(self, node, config):
        super().__init__(node, config)
        qos = QoSProfile(depth=10)

        # Odometry subscription for current pose
        self._sub_odom = node.create_subscription(
            Odometry, "/rtabmap/odom", self._cb_odom, qos
        )
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._have_pose = False

        # Path subscription (from dijkstra_planner)
        self._sub_path = node.create_subscription(
            Path, "/g1_nav2point/path", self._cb_path, qos
        )
        self._path = []
        self._goal_yaw = None

        self._active = False
        self._goal_reached = False
        self._turning = False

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

    def _cb_odom(self, msg: Odometry):
        self._x = float(msg.pose.pose.position.x)
        self._y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        self._yaw = _yaw_from_quat(q.x, q.y, q.z, q.w)
        self._have_pose = True

    def _cb_path(self, msg: Path):
        if not self._active:
            return
        new_path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        old_goal = self._path[-1] if self._path else None
        new_goal = new_path[-1] if new_path else None
        self._path = new_path
        if new_goal != old_goal:
            self._goal_reached = False
        self._goal_yaw = None
        if msg.poses:
            q = msg.poses[-1].pose.orientation
            self._goal_yaw = _yaw_from_quat(q.x, q.y, q.z, q.w)

    def is_available(self) -> bool:
        return self._project_client.service_is_ready()

    def activate(self, params: dict) -> bool:
        self._goal_reached = False
        self._path = []
        self._goal_yaw = None
        self._turning = False
        self._active = True

        x = int(params.get("x", 0))
        y = int(params.get("y", 0))
        has_angle = "angle" in params
        angle = float(params.get("angle", 0.0))

        # Map Gemini's 0-1000 normalized coords onto the ACTUAL camera image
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

        # Reuse one timer across activations: destroy_timer from a callback
        # races the executor (InvalidHandle -> whole manager process dies).
        if self._marker_timer is None:
            self._marker_timer = self._node.create_timer(0.1, self._publish_marker)
        else:
            self._marker_timer.reset()

        self._node.get_logger().info(
            f"NavigateToPoint: goal at ({self._goal_pose.pose.position.x:.2f}, "
            f"{self._goal_pose.pose.position.y:.2f})"
        )
        return True

    def deactivate(self) -> None:
        self._active = False
        if self._marker_timer is not None:
            self._marker_timer.cancel()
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
        self._path = []
        self._goal_yaw = None
        self._goal_reached = False

    def _wz_for_err(self, yaw_err: float) -> float:
        a = abs(yaw_err)
        if self._turning:
            if a <= self._YAW_LEAD:
                self._turning = False
                return 0.0
        else:
            if a < self._YAW_START:
                return 0.0
            self._turning = True
        return math.copysign(self._WZ_CMD, yaw_err)

    def _find_target_point(self):
        """Pure-pursuit lookahead: find the point on the path at _LOOKAHEAD distance ahead."""
        if not self._path:
            return None

        # Find closest point on path
        best_idx = 0
        best_dist = math.hypot(self._path[0][0] - self._x, self._path[0][1] - self._y)
        for i in range(1, len(self._path)):
            d = math.hypot(self._path[i][0] - self._x, self._path[i][1] - self._y)
            if d < best_dist:
                best_dist = d
                best_idx = i

        # Walk forward along path until lookahead distance is reached
        target_idx = best_idx
        accum = 0.0
        for i in range(best_idx, len(self._path) - 1):
            seg = math.hypot(
                self._path[i + 1][0] - self._path[i][0],
                self._path[i + 1][1] - self._path[i][1],
            )
            accum += seg
            target_idx = i + 1
            if accum >= self._LOOKAHEAD:
                break

        return self._path[target_idx]

    def tick(self) -> dict | None:
        if not self._active or not self._have_pose:
            return None

        if not self._path:
            return None

        if self._goal_reached:
            return NOOP_ACTION.copy()

        # Check if we've reached the goal position
        dist_goal = math.hypot(self._path[-1][0] - self._x, self._path[-1][1] - self._y)

        if dist_goal <= self._GOAL_TOLERANCE:
            # Position reached — check yaw
            if self._goal_yaw is not None:
                goal_yaw_err = _wrap_angle(self._goal_yaw - self._yaw)
                if abs(goal_yaw_err) <= self._GOAL_YAW_TOLERANCE:
                    self._goal_reached = True
                    return NOOP_ACTION.copy()
                # Rotate in place to match goal yaw
                wz = self._wz_for_err(goal_yaw_err)
                return {"navigate_cmd": [0.0, 0.0, wz], "base_height_command": 0.78}
            else:
                self._goal_reached = True
                return NOOP_ACTION.copy()

        # Pure-pursuit path following
        target = self._find_target_point()
        if target is None:
            return None

        dx = target[0] - self._x
        dy = target[1] - self._y
        desired_yaw = math.atan2(dy, dx)
        yaw_err = _wrap_angle(desired_yaw - self._yaw)

        wz = self._wz_for_err(yaw_err)

        # Scale forward velocity by yaw alignment and distance (exponential approach)
        yaw_factor = max(0.0, 1.0 - abs(yaw_err) / (math.pi / 2.0))
        dist = math.hypot(dx, dy)
        vx = self._VX_LIMIT * (1.0 - math.exp(-self._EXP_GAIN * dist)) * yaw_factor

        return {"navigate_cmd": [vx, 0.0, wz], "base_height_command": 0.78}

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
