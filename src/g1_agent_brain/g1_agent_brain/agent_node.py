"""Agent ROS 2 node — subscribes to camera via ROS topic.

Start/stop the agent loop via topics:
  ros2 topic pub --once /agent_node/start std_msgs/Empty
  ros2 topic pub --once /agent_node/stop std_msgs/Empty

Send user commands:
  ros2 topic pub --once /agent_node/user_input std_msgs/String "data: 'go to kitchen'"
"""

import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Empty, String

from g1_agent_msgs.srv import ActivateMode

from g1_agent_brain.high_level.dummy_planner import DummyPlanner
from g1_agent_brain.high_level.memory import Memory, MemoryIO, SlamMemoryStore
from g1_agent_brain.high_level.planner import HighLevelPlanner
from g1_agent_brain.low_level.low_level_agent import LowLevelAgent
from g1_agent_brain.harness.voice import RemoteVoiceListener, RosTopicVoiceListener, VoiceListener
from g1_agent_brain.dashboard_server import DashboardServer
from g1_agent_brain.perception.slam_detection_loop import SlamDetectionLoop

logger = logging.getLogger(__name__)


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
        self.declare_parameter('dummy_planner', False)

        model = self.get_parameter('model').get_parameter_value().string_value
        self._replan_interval = self.get_parameter('replan_interval').get_parameter_value().double_value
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

        self._memory_io = MemoryIO(root=memory_root)
        self._slam_store = SlamMemoryStore()
        self._memory = Memory(node=self, io=self._memory_io, slam_store=self._slam_store)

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

        use_dummy = self.get_parameter('dummy_planner').get_parameter_value().bool_value
        if use_dummy:
            self._planner = DummyPlanner(
                memory=self._memory,
                bridge_host=bridge_host,
                bridge_port=bridge_port,
                dashboard=self._dashboard,
            )
            self._planner.initialize()
            self.get_logger().info("Dummy planner initialized (text -> subtask passthrough)")
        else:
            self._planner = HighLevelPlanner(
                gemini_api_key=gemini_key,
                model=model,
                memory=self._memory,
                listener=self._listener,
                bridge_host=bridge_host,
                bridge_port=bridge_port,
                dashboard=self._dashboard,
                get_camera_frame_fn=self.get_camera_frame,
            )
            self._planner.initialize()
            self.get_logger().info("High-level planner initialized")

        self._low_level = LowLevelAgent(
            gemini_api_key=gemini_key,
            model=model,
            node=self,
            memory=self._memory,
            get_camera_frame_fn=self.get_camera_frame,
            dashboard=self._dashboard,
        )
        self.get_logger().info("Low-level agent initialized")

        self._slam_detection = SlamDetectionLoop(
            store=self._slam_store,
            memory=self._memory,
            node=self,
            get_camera_frame_fn=self.get_camera_frame,
            gemini_api_key=gemini_key,
            dinov2_model_path=self.get_parameter('dinov2_model_path').get_parameter_value().string_value,
            dinov2_use_cuda=self.get_parameter('dinov2_use_cuda').get_parameter_value().bool_value,
        )

        self._hl_future: Future | None = None
        self._hl_future_lock = threading.Lock()
        self._hl_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._cancel_event = threading.Event()
        self._ll_replan_event = threading.Event()
        self._running = False
        self._voice_poll_interval = 0.1

        self._timer_cb_group = MutuallyExclusiveCallbackGroup()
        self._input_cb_group = MutuallyExclusiveCallbackGroup()
        self._ll_cb_group = MutuallyExclusiveCallbackGroup()

        self._hl_timer_handle = None
        self._input_timer_handle = None
        self._ll_timer_handle = None

        self._click_cb_group = MutuallyExclusiveCallbackGroup()
        self._click_activate_client = self.create_client(
            ActivateMode, "/motion_mode_manager/activate_mode",
            callback_group=self._click_cb_group)

        # Manual teleop (dashboard Manual tab): velocity -> /g1_teleop/cmd -> manual_teleop mode.
        self._teleop_pub = self.create_publisher(Twist, "/g1_teleop/cmd", 10)
        self._teleop_active = False

        self.create_subscription(Empty, '~/start', self._start_callback, 1)
        self.create_subscription(Empty, '~/stop', self._stop_callback, 1)

        self.get_logger().info("Agent node ready — publish to ~/start to begin")

    # --- dashboard commands ---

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
            threading.Thread(
                target=self._handle_click,
                args=(int(data["u"]), int(data["v"]), float(data["angle_deg"])),
                daemon=True,
            ).start()
        elif cmd == "teleop":
            data = json.loads(text)
            self._publish_teleop(float(data["vx"]), float(data["vy"]), float(data["vyaw"]))
        elif cmd == "teleop_enable":
            threading.Thread(target=self._handle_teleop_enable, daemon=True).start()
        elif cmd == "teleop_disable":
            threading.Thread(target=self._handle_teleop_disable, daemon=True).start()

    def _handle_click(self, u: int, v: int, angle_deg: float) -> None:
        self.get_logger().info("Dashboard click: pixel=(%d,%d) angle=%.0f°" % (u, v, angle_deg))
        # The dashboard JS sends u,v in the camera image's natural pixels. Normalize by the
        # actual frame size (not a hardcoded 512x384) so navigate_to_point maps it back to the
        # right pixel at any resolution — real robot or sim.
        frame = self._latest_frame
        iw = frame.shape[1] if frame is not None else 512
        ih = frame.shape[0] if frame is not None else 384
        params = {"x": int(u / iw * 1000), "y": int(v / ih * 1000)}
        if angle_deg != 0.0:
            params["angle"] = angle_deg
        if self._activate_mode("navigate_to_point", json.dumps(params)):
            self.get_logger().info("Dashboard click: navigate_to_point activated")

    def _activate_mode(self, mode_name: str, params_json: str) -> bool:
        req = ActivateMode.Request()
        req.mode_name = mode_name
        req.parameters_json = params_json
        future = self._click_activate_client.call_async(req)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done() or future.result() is None:
            self.get_logger().error("activate_mode(%s) timed out" % mode_name)
            return False
        resp = future.result()
        if not resp.success:
            self.get_logger().error("activate_mode(%s) failed: %s" % (mode_name, resp.message))
            return False
        return True

    # --- manual teleop (dashboard Manual tab: WASD move, QE turn) ---

    def _publish_teleop(self, vx: float, vy: float, vyaw: float) -> None:
        msg = Twist()
        msg.linear.x = vx
        msg.linear.y = vy
        msg.angular.z = vyaw
        self._teleop_pub.publish(msg)

    def _handle_teleop_enable(self) -> None:
        # Stop the autonomous loop first so it can't fight manual control, then take the base.
        self._stop_callback(Empty())
        if self._activate_mode("manual_teleop", "{}"):
            self._teleop_active = True
            self.get_logger().info("Dashboard: manual_teleop activated (agent loop stopped)")

    def _handle_teleop_disable(self) -> None:
        self._publish_teleop(0.0, 0.0, 0.0)
        self._activate_mode("no_op", "")
        self._teleop_active = False
        self.get_logger().info("Dashboard: manual_teleop released")

    # --- start / stop ---

    def _start_callback(self, msg: Empty):
        if self._running:
            self.get_logger().warn("Agent already running")
            return

        self._slam_detection.start()

        self._running = True
        self._cancel_event.clear()
        self._ll_replan_event.clear()
        self._hl_future = None
        self._hl_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")

        self._hl_timer_handle = self.create_timer(
            self._replan_interval, self._timer_tick,
            callback_group=self._timer_cb_group)
        self._input_timer_handle = self.create_timer(
            self._voice_poll_interval, self._input_tick,
            callback_group=self._input_cb_group)
        self._ll_timer_handle = self.create_timer(
            0.01, self._low_level_tick,
            callback_group=self._ll_cb_group)

        self._dashboard.set_agent_running(True)
        self.get_logger().info("Agent started")

    def _stop_callback(self, msg: Empty):
        if not self._running:
            self.get_logger().warn("Agent not running")
            return

        if self._hl_timer_handle is not None:
            self._hl_timer_handle.cancel()
        if self._input_timer_handle is not None:
            self._input_timer_handle.cancel()
        if self._ll_timer_handle is not None:
            self._ll_timer_handle.cancel()

        self._dashboard.set_agent_running(False)
        self._dashboard.clear_nav_overlay()

        self._cancel_event.set()
        self._low_level.stop()
        self._slam_detection.stop()
        self._hl_pool.shutdown(wait=False)
        self._running = False
        self.get_logger().info("Agent STOPPED")

    # --- high-level timer tick ---

    def _timer_tick(self) -> None:
        with self._hl_future_lock:
            if self._hl_future is not None:
                return
        self._start_planner_future(audio_bytes=b"")

    # --- high-level input tick ---

    def _input_tick(self) -> None:
        typed = None
        if hasattr(self._listener, "get_typed_text"):
            typed = self._listener.get_typed_text()
        if typed:
            self._memory.record_user_input(typed)

        audio = self._listener.flush_audio()
        has_audio = audio is not None and len(audio) > 44

        ll_done = self._ll_replan_event.is_set()
        if ll_done:
            self._ll_replan_event.clear()

        if not (typed or has_audio or ll_done):
            return

        self._cancel_running_future()
        if typed or has_audio:
            self._memory.preempt_active_subtask()
        self._start_planner_future(audio_bytes=audio if has_audio else b"")

    # --- low-level tick ---

    def _low_level_tick(self) -> None:
        try:
            result = self._low_level.run_action_cycle()
            if result == "done":
                self._ll_replan_event.set()
        except Exception:
            logger.exception("Low-level tick failed")
            self._low_level.stop()

    # --- planner future management ---

    def _start_planner_future(self, audio_bytes: bytes) -> None:
        cancel_event = self._cancel_event

        def task():
            cancel_event.clear()
            try:
                return self._planner.run_planning_cycle(
                    audio_bytes=audio_bytes,
                    cancel_check=cancel_event.is_set,
                )
            finally:
                with self._hl_future_lock:
                    self._hl_future = None

        with self._hl_future_lock:
            future = self._hl_pool.submit(task)
            self._hl_future = future

    def _cancel_running_future(self) -> None:
        self._cancel_event.set()
        with self._hl_future_lock:
            self._hl_future = None

    # --- ROS callbacks ---

    def _user_input_callback(self, msg: String):
        text = msg.data.strip()
        if text and hasattr(self._listener, "inject_text"):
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

    def destroy_node(self):
        self.get_logger().info("Shutting down agent...")
        if self._running:
            if self._hl_timer_handle is not None:
                self._hl_timer_handle.cancel()
            if self._input_timer_handle is not None:
                self._input_timer_handle.cancel()
            if self._ll_timer_handle is not None:
                self._ll_timer_handle.cancel()
            self._cancel_event.set()
            self._low_level.stop()
            self._slam_detection.stop()
            self._hl_pool.shutdown(wait=False)
        self._listener.stop()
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
