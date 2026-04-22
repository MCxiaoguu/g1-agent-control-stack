#!/usr/bin/env python3
"""Remote microphone server for the G1 agent.

Captures audio from the local microphone, detects speech turns using RMS-based
voice activity detection, and serves complete turns over HTTP. The agent always
receives a full utterance or nothing — never a fragment mid-sentence.

Usage:
    python mic_server.py [--port 8089]

Endpoints:
    GET  /audio   — returns the most recent complete speech turn as WAV
                    (16kHz int16 mono). Consumed once — second call returns empty.
    POST /mute    — pauses recording for N seconds
    GET  /health  — liveness check

Dependencies (Mac):
    pip install sounddevice numpy
"""

import argparse
import json
import logging
import struct
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import sounddevice as sd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("mic_server")

CAPTURE_RATE = 24000  # sounddevice capture rate
OUTPUT_RATE = 16000   # WAV output rate
BLOCK_SIZE = 2400     # 100ms chunks at 24kHz

SPEECH_RMS_THRESHOLD = 500  # int16-scale RMS threshold for voice activity
SILENCE_TIMEOUT_BLOCKS = 10  # consecutive silent blocks to end a turn (1 second)
PREROLL_BLOCKS = 3           # 300ms of pre-speech audio to keep


def _encode_wav_16k(pcm_int16_bytes: bytes) -> bytes:
    """Wrap raw 16kHz int16 mono PCM bytes in a WAV header."""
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
        OUTPUT_RATE,
        OUTPUT_RATE * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    return header + raw


class MicApp:
    """Captures audio, detects speech turns via VAD, serves complete turns."""

    def __init__(self):
        # Turn detection state (only touched by audio callback thread)
        self._speaking = False
        self._silence_blocks = 0
        self._turn_buffer = bytearray()
        self._preroll: deque[bytes] = deque(maxlen=PREROLL_BLOCKS)

        # Completed turn (shared between callback and HTTP threads)
        self._completed_turn: bytes | None = None
        self._turn_lock = threading.Lock()

        self._stop = False

        self._mute_until: float = 0.0
        self._mute_lock = threading.Lock()

        self._stream: sd.InputStream | None = None

    def start(self) -> None:
        self._stop = False
        self._stream = sd.InputStream(
            samplerate=CAPTURE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=self._audio_callback,
        )
        self._stream.start()
        logger.info("Audio stream started (%dHz capture, %dHz output, %d-sample blocks)",
                     CAPTURE_RATE, OUTPUT_RATE, BLOCK_SIZE)

    def stop(self) -> None:
        self._stop = True
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Stopped")

    def flush_audio(self) -> bytes:
        """Return the most recent complete speech turn as WAV. Consumed once."""
        with self._turn_lock:
            if self._completed_turn is None:
                return _encode_wav_16k(b"")
            pcm_data = self._completed_turn
            self._completed_turn = None
        return _encode_wav_16k(pcm_data)

    def mute(self, seconds: float) -> None:
        with self._mute_lock:
            self._mute_until = time.monotonic() + seconds
        logger.info("Muted for %.1fs", seconds)

    def _is_muted(self) -> bool:
        with self._mute_lock:
            return time.monotonic() < self._mute_until

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice for each 100ms block. Runs VAD and buffers turns."""
        if status:
            logger.warning("Audio status: %s", status)
        if self._is_muted():
            # Reset turn state so muted audio doesn't bleed into next turn
            if self._speaking:
                self._speaking = False
                self._silence_blocks = 0
                self._turn_buffer.clear()
            self._preroll.clear()
            return

        # Resample 24kHz → 16kHz
        samples = indata[:, 0].astype(np.float32)
        n_out = int(len(samples) * OUTPUT_RATE / CAPTURE_RATE)
        indices = np.linspace(0, len(samples) - 1, n_out)
        resampled = np.interp(indices, np.arange(len(samples)), samples).astype(np.int16)
        pcm_bytes = resampled.tobytes()

        # RMS voice activity detection (int16 scale)
        rms = np.sqrt(np.mean(samples ** 2))
        is_speech = rms > SPEECH_RMS_THRESHOLD

        if not self._speaking:
            self._preroll.append(pcm_bytes)
            if is_speech:
                self._speaking = True
                self._silence_blocks = 0
                self._turn_buffer.clear()
                # Flush preroll (includes current block) into turn buffer
                for block in self._preroll:
                    self._turn_buffer.extend(block)
                self._preroll.clear()
        else:
            self._turn_buffer.extend(pcm_bytes)
            if is_speech:
                self._silence_blocks = 0
            else:
                self._silence_blocks += 1
                if self._silence_blocks >= SILENCE_TIMEOUT_BLOCKS:
                    turn_pcm = bytes(self._turn_buffer)
                    duration = len(turn_pcm) / (OUTPUT_RATE * 2)
                    with self._turn_lock:
                        self._completed_turn = turn_pcm
                    logger.info("Turn completed (%.1fs)", duration)
                    self._turn_buffer.clear()
                    self._speaking = False
                    self._silence_blocks = 0


class MicHandler(BaseHTTPRequestHandler):
    """HTTP handler for audio endpoints."""

    def do_GET(self):
        if self.path == "/audio":
            wav_bytes = self.server.app.flush_audio()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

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
        pass


def main():
    parser = argparse.ArgumentParser(description="Remote mic server for G1 agent")
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()

    app = MicApp()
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
