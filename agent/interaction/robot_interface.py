import logging
import time
from typing import Literal

import numpy as np
from openai import OpenAI
from unitree_sdk2py.core.channel import ChannelFactoryInitialize as DDSChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient, action_map

logger = logging.getLogger(__name__)

ROBOT_IP = "192.168.123.164"
CAMERA_PORT = 5555
CAMERA_STREAM_NAME = "head_camera"
DDS_INTERFACE = "enP8p1s0"


class RobotInterface:
    """Hardware boundary: camera, locomotion, gestures, and TTS.

    controller="sdk"   — uses LocoClient for locomotion (built-in sport service).
                         No lerobot/Groot dependency. Supports gestures natively.
    controller="groot" — uses lerobot UnitreeG1 with GrootLocomotionController.
                         Gestures NOT available (controller conflict).
    """

    def __init__(
        self,
        dryrun: bool = False,
        openai_api_key: str | None = None,
        controller: Literal["sdk", "groot"] = "sdk",
    ):
        self._controller_mode = controller
        self._robot = None
        self._loco_client: LocoClient | None = None
        self._arm_client: G1ArmActionClient | None = None
        self._audio_client: AudioClient | None = None
        self._openai_client = None
        self._connected = False
        self.dryrun = dryrun
        self._openai_api_key = openai_api_key

    def connect(self) -> None:
        DDSChannelFactoryInitialize(0, DDS_INTERFACE)

        if self._controller_mode == "groot":
            self._connect_groot()
        else:
            self._connect_sdk()

        self._init_audio()

        if self._openai_api_key:
            self._openai_client = OpenAI(api_key=self._openai_api_key)
            logger.info("OpenAI TTS client initialized")

        self._connected = True

    def _connect_sdk(self) -> None:
        self._loco_client = LocoClient()
        self._loco_client.SetTimeout(10.0)
        self._loco_client.Init()
        logger.info("LocoClient initialized (SDK mode)")

        self._arm_client = G1ArmActionClient()
        self._arm_client.SetTimeout(10.0)
        self._arm_client.Init()
        logger.info("G1ArmActionClient initialized")

        # Camera still via lerobot ZMQ (the G1 server streams it independently)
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
        logger.info("ZMQ camera connected (SDK mode)")

    def _connect_groot(self) -> None:
        from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
        from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
        from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1
        logging.getLogger("lerobot.cameras.zmq.camera_zmq").setLevel(logging.ERROR)

        cfg = UnitreeG1Config(
            is_simulation=False,
            robot_ip=ROBOT_IP,
            dex3=True,
            controller="HolosomaLocomotionController", #Change back to GrootLocomotionController. 
            cameras={
                "head_camera": ZMQCameraConfig(
                    server_address=ROBOT_IP,
                    port=CAMERA_PORT,
                    camera_name=CAMERA_STREAM_NAME,
                    width=640, height=480, fps=30,
                )
            },
        )
        self._robot = UnitreeG1(cfg)
        self._robot.connect()
        logger.info("Lerobot UnitreeG1 connected (Groot mode)")

    def _init_audio(self) -> None:
        self._audio_client = AudioClient()
        self._audio_client.SetTimeout(10.0)
        self._audio_client.Init()
        self._audio_client.SetVolume(100)
        logger.info("AudioClient initialized via DDS")

    def disconnect(self) -> None:
        if self._loco_client is not None:
            self._loco_client.StopMove()
        if self._robot is not None:
            self._robot.disconnect()
        if hasattr(self, "_camera") and self._camera is not None:
            self._camera.disconnect()
        logger.info("Robot disconnected")
        self._connected = False

    # --- camera ---

    def get_camera_frame(self, timeout: float = 5.0) -> np.ndarray | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._controller_mode == "groot":
                obs = self._robot.get_observation()
                frame = obs.get("head_camera")
                if frame is not None and isinstance(frame, np.ndarray):
                    return frame
            else:
                frame = self._camera.async_read()
                if frame is not None and isinstance(frame, np.ndarray):
                    return frame
            time.sleep(0.1)
        logger.warning("Camera frame timeout after %.1fs", timeout)
        return None

    # --- locomotion ---

    def send_locomotion_command(self, lx: float, ly: float, rx: float, ry: float) -> None:
        if self.dryrun:
            return

        if self._controller_mode == "sdk":
            self._loco_client.Move(lx, ly, rx)
        else:
            obs = self._robot.get_observation()
            action = {}
            for k in self._robot.action_features.keys():
                if k in obs and np.isscalar(obs[k]):
                    action[k] = float(obs[k])
                else:
                    action[k] = 0.0
            action["remote.lx"] = lx
            action["remote.ly"] = ly
            action["remote.rx"] = rx
            action["remote.ry"] = ry
            self._robot.send_action(action)

    # --- gestures (SDK mode only) ---

    def execute_gesture(self, name: str) -> None:
        if self.dryrun:
            logger.info("[dryrun] Gesture: %s", name)
            return
        if self._controller_mode == "groot":
            logger.warning("Gestures not available in Groot mode")
            return

        if name == "wave_hand":
            self._loco_client.WaveHand()
        elif name == "shake_hand":
            self._loco_client.ShakeHand()
        elif name in action_map:
            self._arm_client.ExecuteAction(action_map[name])
        else:
            logger.warning("Unknown gesture: %s", name)

    @property
    def available_gestures(self) -> list[str]:
        if self._controller_mode == "groot":
            return []
        return ["wave_hand", "shake_hand"] + list(action_map.keys())

    # --- TTS ---

    def speak(self, text: str) -> float:
        if self.dryrun:
            logger.info("[dryrun] TTS: %s", text)
            return 0.0
        if self._openai_client is None or self._audio_client is None:
            logger.warning("TTS not available, cannot speak: %s", text)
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
                        logger.warning("PlayStream failed: code=%d", ret)
                    total_16k_bytes += len(pcm_16k)
                    time.sleep(len(pcm_16k) / (16000 * 2))

        if len(buf) >= 2:
            pcm_16k = self._resample_24k_to_16k(buf)
            self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
            total_16k_bytes += len(pcm_16k)
            time.sleep(len(pcm_16k) / (16000 * 2))

        audio_duration = total_16k_bytes / (16000 * 2)
        logger.info("TTS: %s (%.1fs)", text, audio_duration)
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

    @property
    def is_connected(self) -> bool:
        return self._connected
