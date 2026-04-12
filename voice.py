import io
import json
import logging
import struct
import threading
import time
import urllib.request

import numpy as np
import sounddevice as sd
from openai import OpenAI

logger = logging.getLogger(__name__)


def _encode_wav(audio_float32: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono audio to a WAV byte string (no scipy dependency)."""
    pcm_int16 = np.clip(audio_float32 * 32767, -32768, 32767).astype(np.int16)
    raw = pcm_int16.tobytes()
    # 44-byte WAV header
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,           # chunk size
        1,            # PCM format
        1,            # mono
        sample_rate,
        sample_rate * 2,  # byte rate (16-bit mono)
        2,            # block align
        16,           # bits per sample
        b"data",
        len(raw),
    )
    return header + raw


class VoiceListener:
    """Background audio capture + OpenAI Whisper transcription.

    Records audio in chunks, sends non-silent chunks to Whisper API,
    and maintains a timestamped transcript buffer that the agent reads
    and flushes each replan cycle.
    """

    def __init__(
        self,
        openai_api_key: str,
        chunk_duration: float = 3.0,
        sample_rate: int = 16000,
        silence_threshold: float = 0.01,
    ):
        self._client = OpenAI(api_key=openai_api_key)
        self._chunk_duration = chunk_duration
        self._sample_rate = sample_rate
        self._silence_threshold = silence_threshold

        self._transcript: list[tuple[float, str]] = []
        self._transcript_lock = threading.Lock()
        self._epoch = time.monotonic()

        self._terminate_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Mute support: when set, recording is paused until _mute_until
        self._mute_until: float = 0.0
        self._mute_lock = threading.Lock()

    def start(self) -> None:
        """Start the background recording + transcription thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._recording_loop, daemon=True, name="voice-listener")
        self._thread.start()
        logger.info("VoiceListener started (chunk=%.1fs, sr=%d)", self._chunk_duration, self._sample_rate)

    def stop(self) -> None:
        """Stop the background thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("VoiceListener stopped")

    def flush_transcript(self) -> list[tuple[float, str]]:
        """Atomically read and clear the transcript buffer. Resets the epoch."""
        with self._transcript_lock:
            result = list(self._transcript)
            self._transcript.clear()
            self._epoch = time.monotonic()
            return result

    @property
    def terminate_requested(self) -> bool:
        return self._terminate_event.is_set()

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
            # Skip recording while muted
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

            # Skip silent chunks
            rms = np.sqrt(np.mean(audio ** 2))
            if rms < self._silence_threshold:
                continue

            # Transcribe via Whisper API
            try:
                wav_bytes = _encode_wav(audio.squeeze(), self._sample_rate)
                wav_file = io.BytesIO(wav_bytes)
                wav_file.name = "audio.wav"

                result = self._client.audio.transcriptions.create(
                    model="whisper-1",
                    file=wav_file,
                )
                text = result.text.strip()
            except Exception:
                logger.warning("Whisper transcription failed", exc_info=True)
                continue

            if not text:
                continue

            logger.info('[whisper] Heard "%s"', text)

            # Check for terminate keyword
            if "terminate" in text.lower():
                self._terminate_event.set()
                return

            # Append to buffer with relative timestamp
            with self._transcript_lock:
                rel_time = time.monotonic() - self._epoch
                self._transcript.append((rel_time, text))


class RemoteVoiceListener:
    """Fetches transcripts from a remote mic server instead of recording locally.

    Drop-in replacement for VoiceListener with the same public API.
    The remote server (mic_server.py) handles audio capture and Whisper transcription.
    """

    def __init__(self, server_url: str, poll_interval: float = 1.0):
        self._server_url = server_url.rstrip("/")
        self._poll_interval = poll_interval

        self._transcript: list[tuple[float, str]] = []
        self._transcript_lock = threading.Lock()
        self._epoch = time.monotonic()

        self._terminate_event = threading.Event()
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

    def flush_transcript(self) -> list[tuple[float, str]]:
        """Atomically read and clear the transcript buffer. Resets the epoch."""
        with self._transcript_lock:
            result = list(self._transcript)
            self._transcript.clear()
            self._epoch = time.monotonic()
            return result

    @property
    def terminate_requested(self) -> bool:
        return self._terminate_event.is_set()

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
                req = urllib.request.Request(f"{self._server_url}/transcript")
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    payload = json.loads(resp.read())
            except Exception:
                logger.warning("Failed to poll mic server", exc_info=True)
                self._stop_event.wait(self._poll_interval)
                continue

            entries = payload.get("entries", [])
            terminate = payload.get("terminate", False)

            if terminate:
                self._terminate_event.set()

            if entries:
                with self._transcript_lock:
                    for _ts, text in entries:
                        logger.info('[asr] Received command "%s"', text)
                        rel_time = time.monotonic() - self._epoch
                        self._transcript.append((rel_time, text))

            self._stop_event.wait(self._poll_interval)
