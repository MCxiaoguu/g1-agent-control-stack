import logging
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from openai import OpenAI
from unitree_sdk2py.core.channel import ChannelFactoryInitialize as DDSChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

from g1_agent_msgs.srv import Describe, ExecuteMotion

from g1_agent.high_level.memory import Memory, MemoryIO
from g1_agent.high_level.planner import HighLevelPlanner
from g1_agent.low_level.executor import ActionExecutor
from g1_agent.low_level.low_level_agent import LowLevelAgent
from g1_agent.low_level.monitor import Monitor
from g1_agent.harness.loop import AgentLoop
from g1_agent.harness.voice import RemoteVoiceListener, TypedVoiceListener, VoiceListener
from g1_agent.logger import DashboardServer

logger = logging.getLogger(__name__)

DDS_INTERFACE = "enP8p1s0"
ROBOT_IP = "192.168.123.164"
CAMERA_PORT = 5555
CAMERA_STREAM_NAME = "head_camera"


class AgentNode(Node):

    def __init__(self):
        super().__init__('agent_node')

        self.declare_parameter('model', 'gemini-robotics-er-1.6-preview')
        self.declare_parameter('replan_interval', 2.0)
        self.declare_parameter('log_level', 'INFO')

        model = self.get_parameter('model').get_parameter_value().string_value
        replan_interval = self.get_parameter('replan_interval').get_parameter_value().double_value
        log_level = self.get_parameter('log_level').get_parameter_value().string_value

        logging.basicConfig(
            level=getattr(logging, log_level),
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            force=True,
        )
        for name in ["httpx", "openai", "google", "urllib3", "cyclonedds",
                      "lerobot", "unitree_sdk2py", "httpcore"]:
            logging.getLogger(name).setLevel(logging.WARNING)

        openai_key = os.environ.get("OPENAI_API_KEY")
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not openai_key:
            self.get_logger().fatal("OPENAI_API_KEY environment variable not set")
            sys.exit(1)
        if not gemini_key:
            self.get_logger().fatal("GEMINI_API_KEY environment variable not set")
            sys.exit(1)

        DDSChannelFactoryInitialize(0, DDS_INTERFACE)

        self._init_tts(openai_key)
        self._init_camera()

        self._backend_clients: dict[str, rclpy.client.Client] = {}
        available_actions = self._discover_backends()

        planner = HighLevelPlanner(gemini_api_key=gemini_key, model=model)
        planner.initialize()
        self.get_logger().info("High-level planner initialized")

        low_level = LowLevelAgent(gemini_api_key=gemini_key, model=model)
        low_level.initialize(available_actions=available_actions)
        self.get_logger().info("Low-level agent initialized")

        # TODO: support --type-as-voice and --mic-server via ROS params
        listener = TypedVoiceListener()
        listener.start()
        self.get_logger().info("Voice listener started")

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
            listener=listener,
            memory=memory,
            dashboard=dashboard,
            replan_interval=replan_interval,
        )

        self._loop.run()
        self.get_logger().info("Agent loop started")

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
                self.get_logger().warn("Timeout waiting for %s", service_name)
                continue

            request = Describe.Request()
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

            if future.result() is None:
                self.get_logger().warn("No response from %s", service_name)
                continue

            resp = future.result()
            self.get_logger().info(
                "Discovered backend: %s (%d actions)", resp.name, len(resp.actions)
            )

            execute_service = service_name.replace('/describe', '/execute')
            execute_client = self.create_client(ExecuteMotion, execute_service)
            if execute_client.wait_for_service(timeout_sec=5.0):
                self._backend_clients[resp.name] = execute_client
            else:
                self.get_logger().warn("No ~/execute service for %s", resp.name)
                continue

            for action, desc in zip(resp.actions, resp.action_descriptions):
                all_actions.append((action, desc))

        self.get_logger().info("Discovery complete: %d total actions from %d backends",
                               len(all_actions), len(self._backend_clients))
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

    def _init_tts(self, openai_key: str) -> None:
        self._openai_client = OpenAI(api_key=openai_key)
        self._audio_client = AudioClient()
        self._audio_client.SetTimeout(10.0)
        self._audio_client.Init()
        self._audio_client.SetVolume(100)
        self.get_logger().info("TTS initialized (OpenAI + AudioClient)")

    def _init_camera(self) -> None:
        from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
        from lerobot.cameras.zmq.camera_zmq import ZMQCamera
        logging.getLogger("lerobot.cameras.zmq.camera_zmq").setLevel(logging.ERROR)
        cam_cfg = ZMQCameraConfig(
            server_address=ROBOT_IP,
            port=CAMERA_PORT,
            camera_name=CAMERA_STREAM_NAME,
            width=640, height=480, fps=30,
        )
        self._camera = ZMQCamera(cam_cfg)
        self._camera.connect()
        self.get_logger().info("ZMQ camera connected")

    def get_camera_frame(self, timeout: float = 5.0) -> np.ndarray | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self._camera.async_read()
            if frame is not None and isinstance(frame, np.ndarray):
                return frame
            time.sleep(0.1)
        self.get_logger().warn("Camera frame timeout after %.1fs", timeout)
        return None

    def speak(self, text: str) -> float:
        if self._openai_client is None or self._audio_client is None:
            self.get_logger().warn("TTS not available, cannot speak: %s", text)
            return 0.0

        stream_id = str(int(time.time() * 1000))
        total_16k_bytes = 0
        buf = b""
        CHUNK_24K = 48000

        with self._openai_client.audio.speech.with_streaming_response.create(
            model="tts-1",
            voice="nova",
            input=text,
            response_format="pcm",
        ) as response:
            for data in response.iter_bytes():
                buf += data
                while len(buf) >= CHUNK_24K:
                    pcm_16k = self._resample_24k_to_16k(buf[:CHUNK_24K])
                    buf = buf[CHUNK_24K:]
                    ret, _ = self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
                    if ret != 0:
                        self.get_logger().warn("PlayStream failed: code=%d", ret)
                    total_16k_bytes += len(pcm_16k)
                    time.sleep(len(pcm_16k) / (16000 * 2))

        if len(buf) >= 2:
            pcm_16k = self._resample_24k_to_16k(buf)
            self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
            total_16k_bytes += len(pcm_16k)
            time.sleep(len(pcm_16k) / (16000 * 2))

        audio_duration = total_16k_bytes / (16000 * 2)
        self.get_logger().info("TTS: %s (%.1fs)", text, audio_duration)
        return audio_duration

    @staticmethod
    def _resample_24k_to_16k(pcm_24k: bytes) -> bytes:
        samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
        n_out = int(len(samples) * 16000 / 24000)
        if n_out == 0:
            return b""
        indices = np.linspace(0, len(samples) - 1, n_out)
        resampled = np.interp(indices, np.arange(len(samples)), samples)
        return resampled.astype(np.int16).tobytes()

    def destroy_node(self):
        self.get_logger().info("Stopping agent...")
        self._loop.stop()
        if hasattr(self, '_camera') and self._camera is not None:
            self._camera.disconnect()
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
