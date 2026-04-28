"""Thin ROS 2 wrapper — forwards Describe/Execute to the holosama_bridge over TCP."""

import json
import logging
import socket

import rclpy
from rclpy.node import Node

from g1_agent_msgs.srv import Describe, ExecuteMotion

logger = logging.getLogger(__name__)


class BridgeClient:
    """JSON-over-TCP client to holosama_bridge."""

    def __init__(self, host: str, port: int):
        self._host = host
        self._port = port
        self._sock: socket.socket | None = None

    def connect(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.connect((self._host, self._port))

    def call(self, req: dict) -> dict:
        if self._sock is None:
            self.connect()
        try:
            self._sock.sendall(json.dumps(req).encode() + b"\n")
            return self._recv_line()
        except (ConnectionResetError, BrokenPipeError, OSError):
            self.connect()
            self._sock.sendall(json.dumps(req).encode() + b"\n")
            return self._recv_line()

    def _recv_line(self) -> dict:
        buf = b""
        while b"\n" not in buf:
            data = self._sock.recv(65536)
            if not data:
                raise ConnectionError("bridge closed")
            buf += data
        line, _ = buf.split(b"\n", 1)
        return json.loads(line)

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None


class HolosamaControllerNode(Node):

    def __init__(self):
        super().__init__('holosama_controller_node')

        self.declare_parameter('bridge_host', '127.0.0.1')
        self.declare_parameter('bridge_port', 9876)

        host = self.get_parameter('bridge_host').get_parameter_value().string_value
        port = self.get_parameter('bridge_port').get_parameter_value().integer_value

        self._bridge = BridgeClient(host, port)
        try:
            self._bridge.connect()
            self.get_logger().info('Connected to bridge at %s:%d', host, port)
        except ConnectionRefusedError:
            self.get_logger().error(f'Bridge not running at {host}:{port} — start holosama_bridge.py first')

        self.create_service(Describe, '~/describe', self._describe_callback)
        self.create_service(ExecuteMotion, '~/execute', self._execute_callback)

        self.get_logger().info('HolosamaControllerNode ready')

    def _describe_callback(self, request, response):
        try:
            resp = self._bridge.call({"cmd": "describe"})
            response.name = resp.get("name", "")
            response.description = resp.get("description", "")
            response.actions = resp.get("actions", [])
            response.action_descriptions = resp.get("action_descriptions", [])
        except Exception as e:
            self.get_logger().error('Bridge describe failed: %s', e)
            response.name = "holosama_controller"
            response.description = "bridge unavailable"
            response.actions = []
            response.action_descriptions = []
        return response

    def _execute_callback(self, request, response):
        params = {}
        if request.parameters_json:
            try:
                params = json.loads(request.parameters_json)
            except json.JSONDecodeError:
                response.success = False
                response.message = f'Invalid parameters_json: {request.parameters_json}'
                return response

        try:
            resp = self._bridge.call({
                "cmd": "execute",
                "action": request.action,
                "params": params,
            })
            response.success = resp.get("ok", False)
            response.message = resp.get("error", "")
        except Exception as e:
            self.get_logger().error('Bridge execute failed: %s', e)
            response.success = False
            response.message = str(e)

        return response

    def destroy_node(self):
        self._bridge.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HolosamaControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
