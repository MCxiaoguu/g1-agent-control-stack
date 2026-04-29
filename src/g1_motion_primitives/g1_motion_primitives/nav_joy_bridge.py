#!/usr/bin/env python3
"""Subscribes to Joy commands from the navigation stack and forwards them to the bridge as locomotion commands."""

import json
import socket

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Joy


class NavJoyBridge(Node):

    def __init__(self):
        super().__init__('nav_joy_bridge')
        self.declare_parameter('joy_topic', '/g1_nav2point/auto_joy')
        self.declare_parameter('bridge_host', '127.0.0.1')
        self.declare_parameter('bridge_port', 9876)

        joy_topic = self.get_parameter('joy_topic').value
        host = self.get_parameter('bridge_host').get_parameter_value().string_value
        port = self.get_parameter('bridge_port').get_parameter_value().integer_value

        self._host = host
        self._port = port
        self._sock = None
        self._connect()

        qos = QoSProfile(depth=10)
        self.create_subscription(Joy, joy_topic, self.cb_joy, qos)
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

    def cb_joy(self, msg: Joy):
        if len(msg.axes) < 3:
            return
        lx = float(msg.axes[0])
        ly = float(msg.axes[1])
        rx = float(msg.axes[2])
        self._send({"cmd": "locomotion", "lx": lx, "ly": ly, "rx": rx, "ry": 0.0})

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
