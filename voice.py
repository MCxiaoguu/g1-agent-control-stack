import json
import logging
import struct
import threading
import time
import urllib.request

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


def _encode_wav_from_pcm16(pcm_int16_bytes: bytes, sample_rate: int) -> bytes:
    """Wrap raw int16 mono PCM bytes in a WAV header."""
    raw = pcm_int16_bytes
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    return header + raw


class VoiceListener:
    """Background audio capture that buffers raw audio for the agent.

    Records audio in chunks and accumulates int16 PCM samples. The agent
    flushes the buffer each replan cycle and sends WAV bytes to Gemini.
    """

    def __init__(
        self,
        chunk_duration: float = 3.0,
        sample_rate: int = 16000,
    ):
        self._chunk_duration = chunk_duration
        self._sample_rate = sample_rate

        self._audio_buffer = bytearray()
        self._audio_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._mute_until: float = 0.0
        self._mute_lock = threading.Lock()

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._recording_loop, daemon=True, name="voice-listener")
        self._thread.start()
        logger.info("VoiceListener started (chunk=%.1fs, sr=%d)", self._chunk_duration, self._sample_rate)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("VoiceListener stopped")

    def flush_audio(self) -> bytes:
        """Atomically read and clear the audio buffer. Returns WAV bytes, or b'' if empty."""
        with self._audio_lock:
            pcm_data = bytes(self._audio_buffer)
            self._audio_buffer.clear()
        if not pcm_data:
            return b""
        return _encode_wav_from_pcm16(pcm_data, self._sample_rate)

    def mute(self, seconds: float) -> None:
        """Pause recording for `seconds` to avoid self-hearing during TTS."""
        with self._mute_lock:
            self._mute_until = time.monotonic() + seconds

    def _is_muted(self) -> bool:
        with self._mute_lock:
            return time.monotonic() < self._mute_until

    def _recording_loop(self) -> None:
        num_samples = int(self._chunk_duration * self._sample_rate)

        while not self._stop_event.is_set():
            if self._is_muted():
                time.sleep(0.2)
                continue

            try:
                audio = sd.rec(
                    num_samples,
                    samplerate=self._sample_rate,
                    channels=1,
                    dtype="float32",
                    blocking=True,
                )
            except Exception:
                logger.warning("Audio recording failed", exc_info=True)
                time.sleep(1.0)
                continue

            if self._stop_event.is_set():
                break

            # Convert float32 to int16 PCM and accumulate
            pcm_int16 = np.clip(audio.squeeze() * 32767, -32768, 32767).astype(np.int16)
            with self._audio_lock:
                self._audio_buffer.extend(pcm_int16.tobytes())


class RemoteVoiceListener:
    """Fetches raw audio from a remote mic server instead of recording locally.

    Drop-in replacement for VoiceListener with the same public API.
    The remote server (mic_server.py) handles audio capture and resampling.
    """

    def __init__(self, server_url: str, poll_interval: float = 1.0):
        self._server_url = server_url.rstrip("/")
        self._poll_interval = poll_interval

        self._audio_buffer = bytearray()
        self._audio_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="remote-voice"
        )
        self._thread.start()
        logger.info("RemoteVoiceListener started (server=%s)", self._server_url)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("RemoteVoiceListener stopped")

    def flush_audio(self) -> bytes:
        """Atomically read and clear the audio buffer. Returns WAV bytes, or b'' if empty."""
        with self._audio_lock:
            pcm_data = bytes(self._audio_buffer)
            self._audio_buffer.clear()
        if not pcm_data:
            return b""
        return _encode_wav_from_pcm16(pcm_data, sample_rate=16000)

    def mute(self, seconds: float) -> None:
        """Tell the remote server to pause recording."""
        try:
            data = json.dumps({"seconds": seconds}).encode()
            req = urllib.request.Request(
                f"{self._server_url}/mute",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=2.0)
        except Exception:
            logger.warning("Failed to send mute to mic server", exc_info=True)

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                req = urllib.request.Request(f"{self._server_url}/audio")
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    wav_bytes = resp.read()
            except Exception:
                logger.warning("Failed to poll mic server", exc_info=True)
                self._stop_event.wait(self._poll_interval)
                continue

            # Strip the 44-byte WAV header, accumulate raw PCM
            if len(wav_bytes) > 44:
                raw_pcm = wav_bytes[44:]
                with self._audio_lock:
                    self._audio_buffer.extend(raw_pcm)

            self._stop_event.wait(self._poll_interval)
