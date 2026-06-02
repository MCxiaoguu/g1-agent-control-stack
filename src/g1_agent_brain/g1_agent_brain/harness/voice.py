import json
import logging
import struct
import threading
import time
import urllib.request

import numpy as np

logger = logging.getLogger(__name__)


def _encode_wav_from_pcm16(pcm_int16_bytes: bytes, sample_rate: int) -> bytes:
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
    """Local mic: background audio capture, buffers raw audio for the agent."""

    def __init__(self, chunk_duration: float = 3.0, sample_rate: int = 16000):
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
        """Atomically read and clear the buffer. Returns WAV bytes."""
        with self._audio_lock:
            pcm_data = bytes(self._audio_buffer)
            self._audio_buffer.clear()
        if not pcm_data:
            return b""
        return _encode_wav_from_pcm16(pcm_data, self._sample_rate)

    def mute(self, seconds: float) -> None:
        """Pause recording to avoid capturing robot's own TTS output."""
        with self._mute_lock:
            self._mute_until = time.monotonic() + seconds

    def _is_muted(self) -> bool:
        with self._mute_lock:
            return time.monotonic() < self._mute_until

    def _recording_loop(self) -> None:
        # Lazy import: only the local-mic path needs PortAudio, and CFFI fails to dlopen its
        # versioned soname under QEMU. voice_mode=topic/remote must not require it at import.
        import sounddevice as sd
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

            pcm_int16 = np.clip(audio.squeeze() * 32767, -32768, 32767).astype(np.int16)
            with self._audio_lock:
                self._audio_buffer.extend(pcm_int16.tobytes())


class RemoteVoiceListener:
    """Remote mic: polls a mic_server for complete speech turns.

    Drop-in replacement for VoiceListener with the same public API.
    """

    def __init__(self, server_url: str, poll_interval: float = 0.5):
        self._server_url = server_url.rstrip("/")
        self._poll_interval = poll_interval

        self._pending_turn: bytes = b""
        self._turn_lock = threading.Lock()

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
        """Return the latest complete speech turn as WAV, or b'' if none ready."""
        with self._turn_lock:
            turn = self._pending_turn
            self._pending_turn = b""
            return turn

    def mute(self, seconds: float) -> None:
        """Tell the remote mic server to pause recording."""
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

            if len(wav_bytes) > 44:
                with self._turn_lock:
                    self._pending_turn = wav_bytes
                logger.info("[remote] Received complete speech turn (%.1f KB)",
                            len(wav_bytes) / 1024)

            self._stop_event.wait(self._poll_interval)


# Minimal WAV: 44-byte header + 160 bytes of silence (10ms @ 16kHz)
_SILENCE_WAV = _encode_wav_from_pcm16(b"\x00" * 160, 16000)


class TypedVoiceListener:
    """Keyboard input as voice: type commands in terminal.

    Drop-in replacement for VoiceListener. Typed text is stored and
    retrievable via `get_typed_text()`. `flush_audio()` returns a
    minimal silent WAV to trigger voice detection in the loop.
    """

    def __init__(self):
        self._pending_text: str | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._input_loop, daemon=True, name="typed-voice")
        self._thread.start()
        logger.info("TypedVoiceListener started (type commands in terminal)")

    def stop(self) -> None:
        self._stop_event.set()
        logger.info("TypedVoiceListener stopped")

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

    def mute(self, seconds: float) -> None:
        pass

    def _input_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = input()
                if text.strip():
                    with self._lock:
                        self._pending_text = text.strip()
                    logger.info("[typed] Command: %s", text.strip())
            except EOFError:
                break


class RosTopicVoiceListener:
    """ROS topic voice: receives text via inject_text(), no actual audio.

    Drop-in replacement for VoiceListener. Used when voice_mode='topic'
    and commands arrive via the ~/user_input ROS topic.
    """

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
