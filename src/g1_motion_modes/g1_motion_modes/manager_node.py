#!/usr/bin/env python3
"""MotionModeManager — owns the control loop, bridge connection, and all mode instances."""

import importlib
import inspect
import json
import pkgutil
import socket

import rclpy
from g1_agent_msgs.msg import MotionModeInfo, MotionModeList, MotionModeStatus
from g1_agent_msgs.srv import ActivateMode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from g1_motion_modes import modes as modes_package
from g1_motion_modes.base import NOOP_ACTION, MotionModeBase, NoOpMode


class MotionModeManager(Node):

    def __init__(self):
        super().__init__("motion_mode_manager")

        self.declare_parameter("bridge_host", "127.0.0.1")
        self.declare_parameter("bridge_port", 9876)
        self.declare_parameter("control_rate_hz", 20.0)

        self._bridge_host = self.get_parameter("bridge_host").value
        self._bridge_port = self.get_parameter("bridge_port").value
        control_rate = self.get_parameter("control_rate_hz").value

        self._sock = None
        self._connect_bridge()

        self._no_op = NoOpMode()
        self._active_mode = self._no_op
        self._stale_mode = self._no_op
        self._modes = {}
        self._discover_modes()

        transient_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self._pub_available = self.create_publisher(MotionModeList, "~/available_modes", transient_qos)
        self._pub_status = self.create_publisher(MotionModeStatus, "~/status", reliable_qos)
        self.create_service(ActivateMode, "~/activate_mode", self._handle_activate)
        self.create_timer(1.0 / control_rate, self._tick)
        self.create_timer(2.0, self._publish_available)

        self._publish_available()
        self._publish_status(MotionModeStatus.IDLE, "ready")
        self.get_logger().info(
            f"MotionModeManager: {len(self._modes)} modes loaded, "
            f"bridge={self._bridge_host}:{self._bridge_port}, rate={control_rate}Hz"
        )

    def _connect_bridge(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.connect((self._bridge_host, self._bridge_port))
            self.get_logger().info(f"Connected to bridge at {self._bridge_host}:{self._bridge_port}")
        except ConnectionRefusedError:
            self.get_logger().warn(f"Bridge not available at {self._bridge_host}:{self._bridge_port}")
            self._sock = None

    def _send_to_bridge(self, action: dict):
        payload = {"cmd": "motion", **action}
        if self._sock is None:
            self._connect_bridge()
            if self._sock is None:
                return
        try:
            self._sock.sendall(json.dumps(payload).encode() + b"\n")
            self._recv_line()
        except (ConnectionResetError, BrokenPipeError, OSError):
            self.get_logger().warn("Bridge connection lost, reconnecting")
            self._sock = None
            self._connect_bridge()

    def _recv_line(self):
        buf = b""
        while b"\n" not in buf:
            data = self._sock.recv(65536)
            if not data:
                raise ConnectionError("bridge closed")
            buf += data

    def _discover_modes(self):
        for importer, modname, ispkg in pkgutil.iter_modules(modes_package.__path__):
            module = importlib.import_module(f"g1_motion_modes.modes.{modname}")
            for name, cls in inspect.getmembers(module, inspect.isclass):
                if issubclass(cls, MotionModeBase) and cls is not MotionModeBase:
                    config = self._load_mode_config(cls.name)
                    instance = cls(self, config)
                    self._modes[cls.name] = instance
                    self.get_logger().info(f"Discovered mode: {cls.name}")

    def _load_mode_config(self, mode_name: str) -> dict:
        try:
            from ament_index_python.packages import get_package_share_directory
            import os
            import yaml
            config_path = os.path.join(
                get_package_share_directory("g1_motion_modes"), "config", f"{mode_name}.yaml"
            )
            if os.path.exists(config_path):
                with open(config_path) as f:
                    return yaml.safe_load(f) or {}
        except Exception:
            pass
        return {}

    def _publish_available(self):
        msg = MotionModeList()
        for mode in self._modes.values():
            info = MotionModeInfo()
            info.name = mode.name
            info.description = mode.description
            info.parameter_schema_json = json.dumps(mode.parameter_schema)
            info.tool_spec_json = json.dumps(mode.tool_spec)
            info.available = mode.is_available()
            msg.modes.append(info)
        self._pub_available.publish(msg)

    def _publish_status(self, status: int, message: str):
        msg = MotionModeStatus()
        msg.active_mode = self._active_mode.name
        msg.status = status
        msg.message = message
        self._pub_status.publish(msg)

    def _handle_activate(self, request, response):
        mode_name = request.mode_name
        if mode_name == "no_op":
            self._stale_mode.deactivate()
            self._stale_mode = self._active_mode
            self._active_mode = self._no_op
            self._no_op.activate({})
            self._publish_status(MotionModeStatus.IDLE, "stopped")
            response.success = True
            response.message = "Stopped"
            return response

        if mode_name not in self._modes:
            response.success = False
            response.message = f"Unknown mode: {mode_name}"
            return response

        mode = self._modes[mode_name]
        if not mode.is_available():
            response.success = False
            response.message = f"Mode {mode_name} is not available"
            return response

        try:
            params = json.loads(request.parameters_json) if request.parameters_json else {}
        except json.JSONDecodeError as e:
            response.success = False
            response.message = f"Invalid parameters JSON: {e}"
            return response

        self._stale_mode.deactivate()
        self._stale_mode = self._active_mode
        self._active_mode = mode
        ok = mode.activate(params)

        if ok:
            self._publish_status(MotionModeStatus.RUNNING, f"activated {mode_name}")
            response.success = True
            response.message = f"Activated {mode_name}"
        else:
            self._active_mode = self._no_op
            self._publish_status(MotionModeStatus.ERROR, f"failed to activate {mode_name}")
            response.success = False
            response.message = f"Failed to activate {mode_name}"

        return response

    def _tick(self):
        if self._active_mode.is_finished() and self._active_mode is not self._no_op:
            self._active_mode.deactivate()
            self._active_mode = self._no_op
            self._stale_mode = self._no_op
            self._publish_status(MotionModeStatus.FINISHED, "mode completed")
            self._send_to_bridge(NOOP_ACTION)
            return

        action = self._active_mode.tick()
        if action is not None:
            if self._stale_mode is not self._no_op:
                self._stale_mode.deactivate()
                self._stale_mode = self._no_op
            self._send_to_bridge(action)
        else:
            stale_action = self._stale_mode.tick()
            self._send_to_bridge(stale_action if stale_action is not None else NOOP_ACTION)

    def destroy_node(self):
        self._active_mode.deactivate()
        self._stale_mode.deactivate()
        if self._sock:
            self._sock.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MotionModeManager()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
