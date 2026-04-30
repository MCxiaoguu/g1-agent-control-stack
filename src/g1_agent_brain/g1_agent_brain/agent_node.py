"""Agent ROS 2 node — subscribes to camera via ROS topic, talks to bridge for TTS.

Start/stop the agent loop via topics:
  ros2 topic pub --once /agent_node/start std_msgs/Empty
  ros2 topic pub --once /agent_node/stop std_msgs/Empty

Send user commands:
  ros2 topic pub --once /agent_node/user_input std_msgs/String "data: 'go to kitchen'"
"""

import json
import logging
import math
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.qos import QoSProfile
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import Image
from std_msgs.msg import Empty, Header, String

from g1_agent_msgs.srv import Describe, ExecuteMotion, ProjectPixel

from g1_agent_brain.high_level.memory import Memory, MemoryIO, SlamMemoryStore, SlamSnapshot
from g1_agent_brain.high_level.planner import HighLevelPlanner
from g1_agent_brain.low_level.executor import ActionExecutor
from g1_agent_brain.low_level.low_level_agent import LowLevelAgent
from g1_agent_brain.low_level.monitor import Monitor
from g1_agent_brain.harness.loop import AgentLoop
from g1_agent_brain.harness.voice import RemoteVoiceListener, VoiceListener, _encode_wav_from_pcm16
from dashboard.server import DashboardServer
from g1_agent_brain.perception.slam_detection_loop import SlamDetectionLoop
from g1_agent_brain.perception.visual_embedder import VisualEmbedder

logger = logging.getLogger(__name__)

_SILENCE_WAV = _encode_wav_from_pcm16(b"\x00" * 160, 16000)


class RosTopicVoiceListener:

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
        self.declare_parameter('agent_log_only', False)
        self.declare_parameter('voice_mode', 'topic')
        self.declare_parameter('mic_server_url', 'http://192.168.123.100:8089')
        self.declare_parameter('memory_root', '/ros2_ws/g1-agent/artifacts/memory')
        self.declare_parameter('dinov2_model_path', '/ros2_ws/g1-agent/models/dinov2_small.onnx')
        self.declare_parameter('dinov2_use_cuda', False)

        model = self.get_parameter('model').get_parameter_value().string_value
        replan_interval = self.get_parameter('replan_interval').get_parameter_value().double_value
        log_level = self.get_parameter('log_level').get_parameter_value().string_value
        bridge_host = self.get_parameter('bridge_host').get_parameter_value().string_value
        bridge_port = self.get_parameter('bridge_port').get_parameter_value().integer_value
        camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        agent_log_only = self.get_parameter('agent_log_only').get_parameter_value().bool_value
        voice_mode = self.get_parameter('voice_mode').get_parameter_value().string_value
        mic_server_url = self.get_parameter('mic_server_url').get_parameter_value().string_value
        memory_root = self.get_parameter('memory_root').get_parameter_value().string_value

        logging.basicConfig(
            level=getattr(logging, log_level),
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            force=True,
        )
        noisy_loggers = ["httpx", "openai", "google", "urllib3", "httpcore"]
        if agent_log_only:
            noisy_loggers += [
                "launch", "launch_ros", "foxglove_bridge",
                "rtabmap", "rgbd_odometry", "octomap_server",
                "robot_state_publisher", "joint_state_publisher",
                "realsense2_camera_node", "livox_lidar_publisher",
                "tf2_ros", "tf2", "rcl", "rclpy",
            ]
            logging.getLogger().setLevel(logging.WARNING)
            logging.getLogger("g1_agent").setLevel(getattr(logging, log_level))
            logging.getLogger("bridge").setLevel(getattr(logging, log_level))
        for name in noisy_loggers:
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
                f"Bridge not running at {bridge_host}:{bridge_port} — start lerobot_bridge.py first"
            )

        self._memory_io = MemoryIO(root=memory_root)
        self._slam_store = SlamMemoryStore()
        self._memory = Memory(io=self._memory_io, slam_store=self._slam_store)

        self._dashboard = DashboardServer(
            memory=self._memory,
            command_callback=self._dashboard_command,
        )
        self._dashboard.start()
        self.get_logger().info("Dashboard at http://0.0.0.0:8080")

        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self.create_subscription(Image, camera_topic, self._image_callback, 1)
        self.get_logger().info("Subscribed to camera: %s" % camera_topic)

        self._pixel_to_pose_client = self.create_client(
            ProjectPixel, "/pixel_to_pose/project_pixel"
        )

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self.create_timer(1.0, self._update_robot_pose)

        self._backend_clients: dict[str, rclpy.client.Client] = {}
        available_actions = self._discover_backends()

        self._planner = HighLevelPlanner(gemini_api_key=gemini_key, model=model)
        self._planner.initialize()
        self.get_logger().info("High-level planner initialized")

        self._low_level = LowLevelAgent(gemini_api_key=gemini_key, model=model)
        self._low_level.initialize(available_actions=available_actions)
        self.get_logger().info("Low-level agent initialized")

        if voice_mode == "remote":
            self._listener = RemoteVoiceListener(server_url=mic_server_url)
            self._listener.start()
            self.get_logger().info("Voice mode: remote mic server at %s" % mic_server_url)
        elif voice_mode == "local":
            self._listener = VoiceListener()
            self._listener.start()
            self.get_logger().info("Voice mode: local microphone")
        else:
            self._listener = RosTopicVoiceListener()
            self.get_logger().info("Voice mode: ROS topic ~/user_input")
        self.create_subscription(String, '~/user_input', self._user_input_callback, 10)

        self._monitor = Monitor()
        self._executor = ActionExecutor(
            service_call_fn=self._execute_motion,
            monitor=self._monitor,
        )

        self._replan_interval = replan_interval
        self._loop: AgentLoop | None = None
        self._hold_timer: rclpy.timer.Timer | None = None

        self._click_pub = self.create_publisher(
            Vector3Stamped, '/pixel_to_pose/command', 10)

        self.create_subscription(Empty, '~/start', self._start_callback, 1)
        self.create_subscription(Empty, '~/stop', self._stop_callback, 1)

        self.get_logger().info("Agent node ready — publish to ~/start to begin")

    def _dashboard_command(self, cmd: str, text: str) -> None:
        if cmd == "start":
            self._start_callback(Empty())
        elif cmd == "stop":
            self._stop_callback(Empty())
        elif cmd == "user_input" and text.strip():
            self._listener.inject_text(text.strip())
            self.get_logger().info("Dashboard user input: %s" % text.strip())
        elif cmd == "click":
            data = json.loads(text)
            msg = Vector3Stamped()
            msg.header = Header(stamp=self.get_clock().now().to_msg())
            msg.vector.x = float(data["u"])
            msg.vector.y = float(data["v"])
            msg.vector.z = float(data["angle_deg"])
            self._click_pub.publish(msg)
            self.get_logger().info(
                "Dashboard click: pixel=(%d,%d) angle=%.0f°"
                % (data["u"], data["v"], data["angle_deg"])
            )

    def _start_callback(self, msg: Empty):
        if self._loop is not None:
            self.get_logger().warn("Agent already running")
            return

        if self._hold_timer is not None:
            self._hold_timer.cancel()
            self._hold_timer = None

        dinov2_path = self.get_parameter('dinov2_model_path').get_parameter_value().string_value
        dinov2_cuda = self.get_parameter('dinov2_use_cuda').get_parameter_value().bool_value
        embedder = None
        if os.path.isfile(dinov2_path):
            embedder = VisualEmbedder(dinov2_path, use_cuda=dinov2_cuda)
            self.get_logger().info(f"DINOv2 embedder loaded from {dinov2_path}")
        else:
            self.get_logger().warn(f"DINOv2 model not found at {dinov2_path} — running without visual dedup")

        slam_detection = SlamDetectionLoop(
            store=self._slam_store,
            memory=self._memory,
            pixel_to_pose_fn=self.pixel_to_pose,
            get_camera_frame_fn=self.get_camera_frame,
            gemini_api_key=os.environ.get("GEMINI_API_KEY"),
            embedder=embedder,
        )

        self._loop = AgentLoop(
            planner=self._planner,
            low_level=self._low_level,
            executor=self._executor,
            get_camera_frame_fn=self.get_camera_frame,
            speak_fn=self.speak,
            listener=self._listener,
            memory=self._memory,
            dashboard=self._dashboard,
            slam_detection=slam_detection,
            replan_interval=self._replan_interval,
        )
        self._loop.run()
        self._dashboard.set_agent_running(True)
        self.get_logger().info("Agent loop STARTED")

    def _stop_callback(self, msg: Empty):
        if self._loop is None:
            self.get_logger().warn("Agent not running")
            return

        self._loop.stop()
        self._loop = None
        self._dashboard.set_agent_running(False)
        self._execute_motion("stop", "{}")
        self._hold_timer = self.create_timer(0.05, self._hold_callback)
        self.get_logger().info("Agent loop STOPPED — holding position")

    def _hold_callback(self):
        self._execute_motion("stop", "{}")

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
        self._dashboard.update_frame(frame)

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
            self.get_logger().warn("No ~/describe services found, retrying in 5s...")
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
                self.get_logger().warn("No ~/execute for %s" % resp.name)
                continue

            for action, desc in zip(resp.actions, resp.action_descriptions):
                all_actions.append((action, desc))

        self.get_logger().info("Discovery: %d actions from %d backends" % (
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
            deadline = time.monotonic() + 5.0
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.01)
            if future.done() and future.result() is not None:
                resp = future.result()
                return (resp.success, resp.message)
            else:
                logger.warning("No response from backend %s", name)
        return (False, "No available backend")

    def pixel_to_pose(self, px: int, py: int, timeout: float = 1.0) -> dict:
        """Project a pixel to a 3D point in the map frame via ProjectPixel service.

        Calls /pixel_to_pose/project_pixel (g1_agent_msgs/srv/ProjectPixel)
        with has_angle=False — point-only, no orientation needed for detection.
        Returns {x, y, z} in the SLAM map frame, or {0, 0, 0} on failure.
        """
        req = ProjectPixel.Request()
        req.u = px
        req.v = py
        req.has_angle = False
        future = self._pixel_to_pose_client.call_async(req)
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.005)
        if not future.done() or future.result() is None:
            logger.warning("pixel_to_pose timed out for pixel (%d, %d)", px, py)
            raise TimeoutError
        resp = future.result()
        if not resp.success:
            logger.warning("pixel_to_pose failed for pixel (%d, %d): %s", px, py, resp.message)
            raise RuntimeError
        return {
            "x": resp.point.point.x,
            "y": resp.point.point.y,
            "z": resp.point.point.z,
        }

    def _update_robot_pose(self) -> None:
        """Timer callback: look up map→pelvis TF and write SlamSnapshot into memory."""
        try:
            t = self._tf_buffer.lookup_transform("map", "pelvis", rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return
        pos = t.transform.translation
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._memory.update("slam", SlamSnapshot(
            x=pos.x, y=pos.y, yaw=math.degrees(yaw), map_summary="",
        ))

    def speak(self, text: str) -> float:
        try:
            resp = self._bridge.call({"cmd": "speak", "text": text})
            return resp.get("duration", 0.0)
        except Exception:
            self.get_logger().warn("Bridge speak failed", exc_info=True)
            return 0.0

    def destroy_node(self):
        self.get_logger().info("Shutting down agent...")
        if self._loop is not None:
            self._loop.stop()
        self._listener.stop()
        self._bridge.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AgentNode()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
