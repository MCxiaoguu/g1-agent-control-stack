#!/usr/bin/env python3
"""Remote microphone server for the G1 agent.

Captures audio from the local microphone, transcribes via OpenAI Whisper,
and serves transcripts over HTTP for the G1 agent to fetch.

Usage:
    OPENAI_API_KEY=sk-... python mic_server.py [--port 8089]

Endpoints:
    GET  /transcript  — returns and clears transcript buffer
    POST /mute        — pauses recording for N seconds
    GET  /health      — liveness check
"""

import argparse
import io
import json
import logging
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import sounddevice as sd
from openai import OpenAI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("mic_server")


def _encode_wav(audio_float32: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono audio to a WAV byte string."""
    pcm_int16 = np.clip(audio_float32 * 32767, -32768, 32767).astype(np.int16)
    raw = pcm_int16.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    return header + raw


class MicApp:
    """Captures audio, transcribes via Whisper, buffers transcripts."""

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

        self._transcript: list[list] = []  # [[timestamp, text], ...]
        self._transcript_lock = threading.Lock()
        self._epoch = time.monotonic()

        self._terminate_requested = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._mute_until: float = 0.0
        self._mute_lock = threading.Lock()

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._recording_loop, daemon=True, name="mic-recorder"
        )
        self._thread.start()
        logger.info(
            "Recording started (chunk=%.1fs, sr=%d, threshold=%.3f)",
            self._chunk_duration,
            self._sample_rate,
            self._silence_threshold,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("Recording stopped")

    def flush_transcript(self) -> tuple[list[list], bool]:
        """Atomically return and clear transcript buffer.

        Returns (entries, terminate_requested).
        """
        with self._transcript_lock:
            result = list(self._transcript)
            self._transcript.clear()
            self._epoch = time.monotonic()
            return result, self._terminate_requested

    def mute(self, seconds: float) -> None:
        with self._mute_lock:
            self._mute_until = time.monotonic() + seconds
        logger.info("Muted for %.1fs", seconds)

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

            rms = np.sqrt(np.mean(audio**2))
            if rms < self._silence_threshold:
                continue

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

            logger.info('[whisper] "%s"', text)

            if "terminate" in text.lower():
                self._terminate_requested = True
                logger.info("Terminate keyword detected")

            with self._transcript_lock:
                rel_time = time.monotonic() - self._epoch
                self._transcript.append([rel_time, text])


class MicHandler(BaseHTTPRequestHandler):
    """HTTP handler for transcript endpoints."""

    def do_GET(self):
        if self.path == "/transcript":
            entries, terminate = self.server.app.flush_transcript()
            body = json.dumps({"entries": entries, "terminate": terminate}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/health":
            body = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/mute":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body)
                seconds = float(data.get("seconds", 0))
            except (json.JSONDecodeError, ValueError):
                self.send_error(400, "Invalid JSON")
                return

            self.server.app.mute(seconds)
            self.send_response(204)
            self.end_headers()

        else:
            self.send_error(404)

    def log_message(self, format, *args):
        # Suppress default stderr logging, use our logger instead
        pass


def main():
    parser = argparse.ArgumentParser(description="Remote mic server for G1 agent")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--chunk-duration", type=float, default=3.0)
    parser.add_argument("--silence-threshold", type=float, default=0.01)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Error: OPENAI_API_KEY environment variable not set")

    app = MicApp(
        openai_api_key=api_key,
        chunk_duration=args.chunk_duration,
        silence_threshold=args.silence_threshold,
    )
    app.start()

    server = HTTPServer(("0.0.0.0", args.port), MicHandler)
    server.app = app

    logger.info("Serving on 0.0.0.0:%d", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        server.server_close()
        logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
