import logging
import struct
import time

import numpy as np

from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1

# Mute the noisy ZMQ camera "no images in message" warnings
logging.getLogger("lerobot.cameras.zmq.camera_zmq").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

ROBOT_IP = "192.168.123.164"
CAMERA_PORT = 5555
CAMERA_STREAM_NAME = "head_camera"
DDS_INTERFACE = "enP8p1s0"
PLAYSTREAM_CHUNK_SIZE = 32000  # ~1s at 16kHz mono 16-bit


class RobotInterface:
    """Unified interface to the G1 robot: motor control (ZMQ) + TTS (DDS)."""

    def __init__(self, dryrun: bool = False, openai_api_key: str | None = None):
        self._robot: UnitreeG1 | None = None
        self._audio_client = None
        self._openai_client = None
        self._connected = False
        self.dryrun = dryrun
        self._openai_api_key = openai_api_key

    def connect(self) -> None:
        """Connect to the robot via lerobot ZMQ and init AudioClient for TTS."""
        cfg = UnitreeG1Config(
            is_simulation=False,
            robot_ip=ROBOT_IP,
            dex3=True,
            controller="GrootLocomotionController",
            cameras={
                "head_camera": ZMQCameraConfig(
                    server_address=ROBOT_IP,
                    port=CAMERA_PORT,
                    camera_name=CAMERA_STREAM_NAME,
                    width=640,
                    height=480,
                    fps=30,
                )
            },
        )
        self._robot = UnitreeG1(cfg)
        self._robot.connect()
        logger.info("Lerobot UnitreeG1 connected")

        # Init DDS AudioClient for speaker playback
        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize as DDSChannelFactoryInitialize,
            )
            from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

            DDSChannelFactoryInitialize(0, DDS_INTERFACE)
            self._audio_client = AudioClient()
            self._audio_client.SetTimeout(10.0)
            self._audio_client.Init()
            self._audio_client.SetVolume(70)
            logger.info("AudioClient initialized via DDS")
        except Exception:
            logger.warning("Failed to initialize AudioClient", exc_info=True)
            self._audio_client = None

        # Init OpenAI client for TTS
        if self._openai_api_key:
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=self._openai_api_key)
            logger.info("OpenAI TTS client initialized")

        self._connected = True

    def disconnect(self) -> None:
        """Full shutdown — sends zero-torque, robot will collapse.
        Only call for final shutdown, never for 'terminate' voice command.
        """
        if self._robot is not None:
            self._robot.disconnect()
            logger.info("Robot disconnected")
        self._connected = False

    def get_camera_frame(self) -> np.ndarray:
        """Return the latest head camera frame as a numpy array (H, W, 3).

        Retries until a valid frame is received (ZMQ camera may need a
        moment to start streaming).
        """
        while True:
            try:
                obs = self._robot.get_observation()
                frame = obs.get("head_camera")
                if frame is not None and isinstance(frame, np.ndarray):
                    return frame
            except Exception:
                pass
            time.sleep(0.1)

    def send_locomotion_command(self, lx: float, ly: float, rx: float, ry: float) -> None:
        """Send locomotion command, preserving current arm/hand joint states.

        Axis semantics (with GrootLocomotionController):
          ly > 0: walk forward
          lx > 0: strafe left (negated internally by controller)
          rx > 0: rotate clockwise (negated internally by controller)
        """
        if self.dryrun:
            return
        try:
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
        except Exception:
            logger.warning("Failed to send locomotion command", exc_info=True)

    def speak(self, text: str) -> float:
        """Generate speech with OpenAI TTS and play through the robot's speaker.

        Returns the duration of the audio in seconds (0.0 on failure/dryrun).
        """
        if self.dryrun:
            logger.info("[dryrun] TTS: %s", text)
            return 0.0
        if self._openai_client is None or self._audio_client is None:
            logger.warning("TTS not available, cannot speak: %s", text)
            return 0.0
        try:
            # Generate speech via OpenAI TTS (returns 24kHz mono 16-bit PCM)
            response = self._openai_client.audio.speech.create(
                model="tts-1",
                voice="nova",
                input=text,
                response_format="pcm",
            )
            raw_24k = response.read()

            # Resample 24kHz -> 16kHz for the robot speaker
            samples_24k = np.frombuffer(raw_24k, dtype=np.int16).astype(np.float32)
            n_out = int(len(samples_24k) * 16000 / 24000)
            indices = np.linspace(0, len(samples_24k) - 1, n_out)
            samples_16k = np.interp(indices, np.arange(len(samples_24k)), samples_24k)
            pcm_data = samples_16k.astype(np.int16).tobytes()

            audio_duration = len(pcm_data) / (16000 * 2)
            logger.info("TTS: %s (%.1fs)", text, audio_duration)

            # Stream to robot speaker in chunks
            stream_id = str(int(time.time() * 1000))
            offset = 0
            while offset < len(pcm_data):
                chunk = pcm_data[offset:offset + PLAYSTREAM_CHUNK_SIZE]
                ret_code, _ = self._audio_client.PlayStream("agent_tts", stream_id, chunk)
                if ret_code != 0:
                    logger.warning("PlayStream failed at offset %d: code=%d", offset, ret_code)
                    break
                offset += PLAYSTREAM_CHUNK_SIZE
                # Sleep proportional to chunk duration to avoid buffer overflow
                time.sleep(len(chunk) / (16000 * 2))

            return audio_duration
        except Exception:
            logger.warning("TTS failed", exc_info=True)
            return 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected
