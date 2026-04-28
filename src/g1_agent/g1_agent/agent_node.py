"""Agent ROS 2 node — subscribes to camera via ROS topic, talks to bridge for TTS."""

import json
import logging
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from g1_agent_msgs.srv import Describe, ExecuteMotion

from g1_agent.high_level.memory import Memory, MemoryIO
from g1_agent.high_level.planner import HighLevelPlanner
from g1_agent.low_level.executor import ActionExecutor
from g1_agent.low_level.low_level_agent import LowLevelAgent
from g1_agent.low_level.monitor import Monitor
from g1_agent.harness.loop import AgentLoop
from g1_agent.harness.voice import _encode_wav_from_pcm16
from g1_agent.logger import DashboardServer

logger = logging.getLogger(__name__)

ROBOT_IP = "192.168.123.164"
_SILENCE_WAV = _encode_wav_from_pcm16(b"\x00" * 160, 16000)


class RosTopicVoiceListener:
    """Drop-in replacement for TypedVoiceListener that receives text via ROS topic."""

    def __init__(self):
        self._pending_text: str | None = None
        self._lock = threading.Lock()

    def inject_text(self, text: str):
        with self._lock:
            self._pending_text = text

    def start(self):
        pass

    def stop(self):
        pass

    def flush_audio(self) -> bytes:
        with self._lock:
            if self._pending_text is not None:
                return _SILENCE_WAV
            return b""

    def get_typed_text(self) -> str | None:
        with self._lock:
            text = self._pending_text
            self._pending_text = None
            return text

    def mute(self, seconds: float):
        pass
CAMERA_PORT = 5555


class BridgeClient:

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


class AgentNode(Node):

    def __init__(self):
        super().__init__('agent_node')

        self.declare_parameter('model', 'gemini-robotics-er-1.6-preview')
        self.declare_parameter('replan_interval', 2.0)
        self.declare_parameter('log_level', 'INFO')
        self.declare_parameter('bridge_host', '127.0.0.1')
        self.declare_parameter('bridge_port', 9876)
        self.declare_parameter('camera_topic', '/camera/camera/color/image_raw')

        model = self.get_parameter('model').get_parameter_value().string_value
        replan_interval = self.get_parameter('replan_interval').get_parameter_value().double_value
        log_level = self.get_parameter('log_level').get_parameter_value().string_value
        bridge_host = self.get_parameter('bridge_host').get_parameter_value().string_value
        bridge_port = self.get_parameter('bridge_port').get_parameter_value().integer_value
        camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value

        logging.basicConfig(
            level=getattr(logging, log_level),
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            force=True,
        )
        for name in ["httpx", "openai", "google", "urllib3", "httpcore"]:
            logging.getLogger(name).setLevel(logging.WARNING)

        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not gemini_key:
            self.get_logger().fatal("GEMINI_API_KEY environment variable not set")
            sys.exit(1)

        self._bridge = BridgeClient(bridge_host, bridge_port)
        try:
            self._bridge.connect()
            self._bridge.call({"cmd": "ping"})
            self.get_logger().info("Bridge connected at %s:%d" % (bridge_host, bridge_port))
        except ConnectionRefusedError:
            self.get_logger().error(
                f"Bridge not running at {bridge_host}:{bridge_port} — start holosama_bridge.py first"
            )

        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self.create_subscription(Image, camera_topic, self._image_callback, 1)
        self.get_logger().info("Subscribed to camera topic: %s" % camera_topic)

        self._backend_clients: dict[str, rclpy.client.Client] = {}
        available_actions = self._discover_backends()

        planner = HighLevelPlanner(gemini_api_key=gemini_key, model=model)
        planner.initialize()
        self.get_logger().info("High-level planner initialized")

        low_level = LowLevelAgent(gemini_api_key=gemini_key, model=model)
        low_level.initialize(available_actions=available_actions)
        self.get_logger().info("Low-level agent initialized")

        self._listener = RosTopicVoiceListener()
        self.create_subscription(String, '~/user_input', self._user_input_callback, 10)
        self.get_logger().info("Listening for user input on ~/user_input topic")

        monitor = Monitor()
        executor = ActionExecutor(
            service_call_fn=self._execute_motion,
            monitor=monitor,
        )

        memory_io = MemoryIO(root="artifacts/memory")
        memory = Memory(io=memory_io)

        dashboard = DashboardServer(
            camera_host=ROBOT_IP,
            camera_port=CAMERA_PORT,
            memory=memory,
        )
        dashboard.start()
        self.get_logger().info("Dashboard started at http://0.0.0.0:8080")

        self._loop = AgentLoop(
            planner=planner,
            low_level=low_level,
            executor=executor,
            get_camera_frame_fn=self.get_camera_frame,
            speak_fn=self.speak,
            listener=self._listener,
            memory=memory,
            dashboard=dashboard,
            replan_interval=replan_interval,
        )

        self._loop.run()
        self.get_logger().info("Agent loop started")

    def _user_input_callback(self, msg: String):
        text = msg.data.strip()
        if text:
            self._listener.inject_text(text)
            self.get_logger().info("User input: %s" % text)

    def _image_callback(self, msg: Image):
        if msg.encoding == 'rgb8':
            frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        elif msg.encoding == 'bgr8':
            raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            frame = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        else:
            frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        with self._frame_lock:
            self._latest_frame = frame

    def get_camera_frame(self, timeout: float = 5.0) -> np.ndarray | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._frame_lock:
                if self._latest_frame is not None:
                    return self._latest_frame.copy()
            time.sleep(0.1)
        self.get_logger().warn("Camera frame timeout after %.1fs" % timeout)
        return None

    def _discover_backends(self) -> list[tuple[str, str]]:
        all_actions: list[tuple[str, str]] = []

        service_names_and_types = self.get_service_names_and_types()
        describe_services = [
            (name, types) for name, types in service_names_and_types
            if name.endswith('/describe')
            and 'g1_agent_msgs/srv/Describe' in types
        ]

        if not describe_services:
            self.get_logger().warn(
                "No backend ~/describe services found, waiting 5s and retrying..."
            )
            time.sleep(5.0)
            service_names_and_types = self.get_service_names_and_types()
            describe_services = [
                (name, types) for name, types in service_names_and_types
                if name.endswith('/describe')
                and 'g1_agent_msgs/srv/Describe' in types
            ]

        for service_name, _ in describe_services:
            client = self.create_client(Describe, service_name)
            if not client.wait_for_service(timeout_sec=5.0):
                self.get_logger().warn("Timeout waiting for %s" % service_name)
                continue

            request = Describe.Request()
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

            if future.result() is None:
                self.get_logger().warn("No response from %s" % service_name)
                continue

            resp = future.result()
            self.get_logger().info(
                "Discovered backend: %s (%d actions)" % (resp.name, len(resp.actions))
            )

            execute_service = service_name.replace('/describe', '/execute')
            execute_client = self.create_client(ExecuteMotion, execute_service)
            if execute_client.wait_for_service(timeout_sec=5.0):
                self._backend_clients[resp.name] = execute_client
            else:
                self.get_logger().warn("No ~/execute service for %s" % resp.name)
                continue

            for action, desc in zip(resp.actions, resp.action_descriptions):
                all_actions.append((action, desc))

        self.get_logger().info("Discovery complete: %d total actions from %d backends" % (
            len(all_actions), len(self._backend_clients)))
        return all_actions

    def _execute_motion(self, action: str, parameters_json: str) -> tuple[bool, str]:
        for name, client in self._backend_clients.items():
            if not client.service_is_ready():
                continue
            request = ExecuteMotion.Request()
            request.action = action
            request.parameters_json = parameters_json
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
            if future.result() is not None:
                resp = future.result()
                return (resp.success, resp.message)
            else:
                logger.warning("No response from backend %s", name)
        return (False, "No available backend")

    def speak(self, text: str) -> float:
        try:
            resp = self._bridge.call({"cmd": "speak", "text": text})
            return resp.get("duration", 0.0)
        except Exception:
            self.get_logger().warn("Bridge speak failed", exc_info=True)
            return 0.0

    def destroy_node(self):
        self.get_logger().info("Stopping agent...")
        self._loop.stop()
        self._bridge.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
