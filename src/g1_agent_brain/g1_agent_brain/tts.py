"""Text-to-speech via OpenAI TTS API + Unitree AudioClient DDS playback.

Ported from lerobot_bridge.py. Streams PCM from OpenAI, resamples 24kHz→16kHz,
and plays through the robot's speaker via the Unitree SDK2 AudioClient over DDS.
"""

import logging
import os
import time

import numpy as np
from openai import OpenAI
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

logger = logging.getLogger("tts")


class TextToSpeech:
    """Streams OpenAI TTS audio to the robot's speaker via Unitree DDS AudioClient."""

    def __init__(self, dds_interface: str = ""):
        """Initialize DDS channel and audio/OpenAI clients.

        Args:
            dds_interface: Network interface for DDS (e.g. "enP8p1s0").
                           Empty string uses default interface.
        """
        if dds_interface:
            ChannelFactoryInitialize(0, dds_interface)
        else:
            ChannelFactoryInitialize(0)

        self._audio_client = AudioClient()
        self._audio_client.SetTimeout(10.0)
        self._audio_client.Init()
        self._audio_client.SetVolume(100)
        logger.info("AudioClient initialized via DDS")

        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            self._openai_client = OpenAI(api_key=openai_key)
            logger.info("OpenAI TTS client initialized")
        else:
            self._openai_client = None
            logger.warning("OPENAI_API_KEY not set — TTS will be unavailable")

    def speak(self, text: str) -> float:
        """Speak text through the robot's speaker. Returns duration in seconds."""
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

        duration = total_16k_bytes / (16000 * 2)
        logger.info("TTS: %s (%.1fs)", text, duration)
        return duration

    @staticmethod
    def _resample_24k_to_16k(pcm_24k: bytes) -> bytes:
        samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
        n_out = int(len(samples) * 16000 / 24000)
        if n_out == 0:
            return b""
        indices = np.linspace(0, len(samples) - 1, n_out)
        resampled = np.interp(indices, np.arange(len(samples)), samples)
        return resampled.astype(np.int16).tobytes()
