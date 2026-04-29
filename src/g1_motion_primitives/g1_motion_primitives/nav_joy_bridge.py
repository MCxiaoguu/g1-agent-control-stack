#!/usr/bin/env python3
"""Subscribes to Joy commands from the navigation stack and forwards them to the bridge as locomotion commands."""

import json
import socket

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from geometry_msgs.msg import Point
from sensor_msgs.msg import Joy
from std_msgs.msg import ColorRGBA, Empty, Header
from visualization_msgs.msg import Marker


class NavJoyBridge(Node):

    def __init__(self):
        super().__init__('nav_joy_bridge')
        self.declare_parameter('joy_topic', '/g1_nav2point/auto_joy')
        self.declare_parameter('bridge_host', '127.0.0.1')
        self.declare_parameter('bridge_port', 9876)
        self.declare_parameter('vx_limit', 0.6)
        self.declare_parameter('vy_limit', 0.6)
        self.declare_parameter('wz_limit', 0.5)

        joy_topic = self.get_parameter('joy_topic').value
        host = self.get_parameter('bridge_host').get_parameter_value().string_value
        port = self.get_parameter('bridge_port').get_parameter_value().integer_value
        self._vx_limit = self.get_parameter('vx_limit').value
        self._vy_limit = self.get_parameter('vy_limit').value
        self._wz_limit = self.get_parameter('wz_limit').value

        self._host = host
        self._port = port
        self._sock = None
        self._killed = False
        self._connect()

        qos = QoSProfile(depth=10)
        self.create_subscription(Joy, joy_topic, self.cb_joy, qos)
        self.create_subscription(Empty, 'killswitch', self.cb_killswitch, qos)
        self._pub_marker = self.create_publisher(Marker, 'motion_cmd_vis', qos)
        self._cmd_vx = 0.0
        self._cmd_vy = 0.0
        self._cmd_wz = 0.0
        self.create_timer(0.1, self._publish_marker)

        self.get_logger().info(f'NavJoyBridge: listening on {joy_topic}, forwarding to {host}:{port}')

    def _connect(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.connect((self._host, self._port))
            self.get_logger().info(f'Connected to bridge at {self._host}:{self._port}')
        except ConnectionRefusedError:
            self.get_logger().warn(f'Bridge not running at {self._host}:{self._port} — will retry on next message')
            self._sock = None

    def _send(self, req: dict):
        if self._sock is None:
            self._connect()
            if self._sock is None:
                return
        try:
            self._sock.sendall(json.dumps(req).encode() + b"\n")
            self._recv_line()
        except (ConnectionResetError, BrokenPipeError, OSError):
            self.get_logger().warn('Bridge connection lost, reconnecting')
            self._connect()
            if self._sock is not None:
                try:
                    self._sock.sendall(json.dumps(req).encode() + b"\n")
                    self._recv_line()
                except (ConnectionResetError, BrokenPipeError, OSError):
                    self.get_logger().error('Bridge reconnect failed')

    def _recv_line(self):
        buf = b""
        while b"\n" not in buf:
            data = self._sock.recv(65536)
            if not data:
                raise ConnectionError("bridge closed")
            buf += data

    def _publish_marker(self):
        m = Marker()
        m.header = Header(stamp=self.get_clock().now().to_msg(), frame_id='pelvis')
        m.ns = 'motion_cmd'
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        magnitude = math.hypot(self._cmd_vx, self._cmd_vy, self._cmd_wz)
        if magnitude < 0.01:
            m.action = Marker.DELETE
            self._pub_marker.publish(m)
            return
        yaw = math.atan2(self._cmd_vy, self._cmd_vx)
        pitch = math.atan2(self._cmd_wz, math.hypot(self._cmd_vx, self._cmd_vy))
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        m.pose.position.x = 0.0
        m.pose.position.y = 0.0
        m.pose.position.z = 0.5
        m.pose.orientation.x = -sy * sp
        m.pose.orientation.y = cy * sp
        m.pose.orientation.z = sy * cp
        m.pose.orientation.w = cy * cp
        m.scale.x = max(magnitude, 0.3)
        m.scale.y = 0.08
        m.scale.z = 0.08
        m.color = ColorRGBA(r=0.0, g=1.0, b=0.3, a=0.9)
        self._pub_marker.publish(m)

    def _send_zero(self):
        self._send({"cmd": "locomotion", "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0})
        self._cmd_vx = 0.0
        self._cmd_vy = 0.0
        self._cmd_wz = 0.0

    def cb_killswitch(self, msg: Empty):
        self._killed = True
        self._send_zero()
        self.get_logger().error('KILLSWITCH ACTIVATED — sending zeros until shutdown')

    def cb_joy(self, msg: Joy):
        if self._killed:
            self._send_zero()
            return
        if len(msg.axes) < 3:
            return
        lx = float(msg.axes[0])
        ly = -float(msg.axes[1])
        rx = float(msg.axes[2])
        self._send({"cmd": "locomotion", "lx": lx, "ly": ly, "rx": rx, "ry": 0.0})

        self._cmd_vx = ly * self._vx_limit
        self._cmd_vy = -lx * self._vy_limit
        self._cmd_wz = -rx * self._wz_limit

    def destroy_node(self):
        if self._sock:
            self._sock.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = NavJoyBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
