"""Rotate-in-place motion mode: rotates the robot by a given number of degrees."""

import math

import rclpy
import tf2_ros

from g1_motion_modes.base import NOOP_ACTION, MotionModeBase


class RotateInPlace(MotionModeBase):

    name = "rotate_in_place"
    description = "Rotate the robot in place by a specified number of degrees. Positive values rotate clockwise (right), negative values rotate counter-clockwise (left)."
    parameter_schema = {
        "type": "object",
        "properties": {
            "degrees": {
                "type": "number",
                "description": "Number of degrees to rotate. Positive = clockwise (right), negative = counter-clockwise (left).",
            },
        },
        "required": ["degrees"],
    }
    tool_spec = {
        "name": "rotate_in_place",
        "description": "Rotate the robot in place by a specified number of degrees. Positive = clockwise (right), negative = counter-clockwise (left).",
        "input_schema": parameter_schema,
    }

    # SONIC integrates commanded wz into a facing-angle target and the gait
    # chases it with ~1s of lag; proportional wz overshoots through the
    # integrator and limit-cycles. Bang-bang with an early cutoff instead:
    # stop commanding once within _LEAD_DEG and let the gait finish the turn.
    _WZ_CMD = 0.4
    _LEAD_DEG = 18.0
    _TOLERANCE_DEG = 10.0

    def __init__(self, node, config):
        super().__init__(node, config)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)
        self._target_yaw = 0.0
        self._active = False
        self._finished = False
        self._coast_start = None

    def _get_current_yaw(self) -> float | None:
        try:
            t = self._tf_buffer.lookup_transform("map", "pelvis", rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        q = t.transform.rotation
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def _angle_diff(self, target: float, current: float) -> float:
        """Signed shortest angular difference from current to target, in radians."""
        return math.atan2(math.sin(target - current), math.cos(target - current))

    def is_available(self) -> bool:
        return self._get_current_yaw() is not None

    def activate(self, params: dict) -> bool:
        self._finished = False
        self._coast_start = None
        self._active = True

        degrees = float(params.get("degrees", 0.0))

        current_yaw = self._get_current_yaw()
        if current_yaw is None:
            self._node.get_logger().error("TF lookup failed during activation")
            self._active = False
            return False

        self._target_yaw = current_yaw - math.radians(degrees)

        self._node.get_logger().info(
            f"RotateInPlace: {degrees:.0f}° (yaw {math.degrees(current_yaw):.0f}° → {math.degrees(self._target_yaw):.0f}°)"
        )
        return True

    def deactivate(self) -> None:
        self._active = False
        self._finished = False

    def tick(self) -> dict | None:
        current_yaw = self._get_current_yaw()
        if current_yaw is None:
            return None

        yaw_err = self._angle_diff(self._target_yaw, current_yaw)
        err_deg = abs(math.degrees(yaw_err))

        if err_deg < self._TOLERANCE_DEG:
            self._finished = True
            return NOOP_ACTION.copy()

        if err_deg < self._LEAD_DEG:
            # Cut off early and let the gait coast to the target; if it
            # settles between tolerance and lead, call it done after 3 sim-s
            # rather than re-engaging (which would limit-cycle).
            now = self._node.get_clock().now().nanoseconds * 1e-9
            if self._coast_start is None:
                self._coast_start = now
            elif now - self._coast_start > 3.0:
                self._finished = True
            return NOOP_ACTION.copy()

        self._coast_start = None
        wz = math.copysign(self._WZ_CMD, yaw_err)
        return {"navigate_cmd": [0.0, 0.0, wz], "base_height_command": 0.78}

    def is_finished(self) -> bool:
        return self._finished
