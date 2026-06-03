"""Manual teleop motion mode — drive the base directly from dashboard velocity commands.

The dashboard's Manual tab maps WASD/QE to a base velocity (vx forward, vy left, vyaw CCW)
and publishes it as a geometry_msgs/Twist on /g1_teleop/cmd. This mode relays that velocity to
the robot bridge as gamepad axes every tick, using the same convention the sim/Holosoma bridge
expects: vx = ly, vy = lx, vyaw = -rx.

A watchdog zeroes the output if no command has arrived within `watchdog_sec` (e.g. the browser
disconnects or a key-up is dropped mid-drive), so the robot never runs away — the dashboard
re-sends the held velocity faster than the watchdog window.

This mode is for manual control only; it is not meant to be invoked by the autonomous agent.
"""

import time

from geometry_msgs.msg import Twist
from rclpy.qos import QoSProfile

from g1_motion_modes.base import MotionModeBase


class ManualTeleop(MotionModeBase):

    name = "manual_teleop"
    description = (
        "Manual dashboard teleop only (WASD/QE). Drives the base directly from /g1_teleop/cmd; "
        "not for autonomous use — the agent should not call this."
    )
    parameter_schema = {"type": "object", "properties": {}}
    tool_spec = {"name": name, "description": description, "input_schema": parameter_schema}

    def __init__(self, node, config):
        super().__init__(node, config)
        cfg = config or {}
        self._watchdog = float(cfg.get("watchdog_sec", 0.5))
        topic = cfg.get("cmd_topic", "/g1_teleop/cmd")
        self._vx = 0.0
        self._vy = 0.0
        self._vyaw = 0.0
        self._last_t = 0.0
        node.create_subscription(Twist, topic, self._cb_cmd, QoSProfile(depth=10))

    def _cb_cmd(self, msg: Twist) -> None:
        self._vx = float(msg.linear.x)
        self._vy = float(msg.linear.y)
        self._vyaw = float(msg.angular.z)
        self._last_t = time.monotonic()

    def is_available(self) -> bool:
        return True

    def activate(self, params: dict) -> bool:
        self._vx = self._vy = self._vyaw = 0.0
        self._last_t = time.monotonic()
        return True

    def deactivate(self) -> None:
        self._vx = self._vy = self._vyaw = 0.0

    def tick(self) -> dict:
        if time.monotonic() - self._last_t > self._watchdog:
            vx = vy = vyaw = 0.0
        else:
            vx, vy, vyaw = self._vx, self._vy, self._vyaw
        # Bridge / Holosoma gamepad convention: vx=ly, vy=lx, vyaw=-rx.
        return {"lx": vy, "ly": vx, "rx": -vyaw, "ry": 0.0}

    def is_finished(self) -> bool:
        return False
