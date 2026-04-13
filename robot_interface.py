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
            self._audio_client.SetVolume(100)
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

        Streams audio — starts playback while TTS is still generating, cutting
        perceived latency from ~2s to ~0.3s.

        Returns the duration of the audio in seconds (0.0 on failure/dryrun).
        """
        if self.dryrun:
            logger.info("[dryrun] TTS: %s", text)
            return 0.0
        if self._openai_client is None or self._audio_client is None:
            logger.warning("TTS not available, cannot speak: %s", text)
            return 0.0
        try:
            stream_id = str(int(time.time() * 1000))
            total_16k_bytes = 0
            buf = b""
            # 48000 bytes of 24kHz int16 = 24000 samples → resamples to
            # 16000 samples = 32000 bytes of 16kHz int16 = one PlayStream chunk.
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

            # Flush remaining audio
            if len(buf) >= 2:
                pcm_16k = self._resample_24k_to_16k(buf)
                self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
                total_16k_bytes += len(pcm_16k)
                time.sleep(len(pcm_16k) / (16000 * 2))

            audio_duration = total_16k_bytes / (16000 * 2)
            logger.info("TTS: %s (%.1fs)", text, audio_duration)
            return audio_duration
        except Exception:
            logger.warning("TTS failed", exc_info=True)
            return 0.0

    @staticmethod
    def _resample_24k_to_16k(pcm_24k: bytes) -> bytes:
        """Resample a chunk of 24kHz int16 PCM to 16kHz."""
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
