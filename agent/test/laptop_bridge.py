"""Laptop mic+speaker bridge for dummy robot testing.

Run this on your MacBook. It captures your voice (mic) and plays robot
speech (speaker) — bridging your laptop's audio hardware to the dummy
test running on another machine (or the same one).

Endpoints:
    GET  /audio   — latest complete speech turn as WAV (consumed once)
    POST /speak   — receive WAV/PCM from robot, play through laptop speaker
    POST /mute    — pause mic recording for N seconds
    GET  /health  — liveness check

Usage (on your MacBook):
    python -m agent.test.laptop_bridge [--port 8089]

Then run the dummy test pointing at this server:
    python -m agent.test.test_with_dummy --mic-server http://<your-mac-ip>:8089

Or if running on the same machine:
    python -m agent.test.test_with_dummy --mic-server http://localhost:8089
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("laptop_bridge")

CAPTURE_RATE = 24000
OUTPUT_RATE = 16000
BLOCK_SIZE = 2400
SPEECH_RMS_THRESHOLD = 500
SILENCE_TIMEOUT_BLOCKS = 10
PREROLL_BLOCKS = 3
PLAYBACK_RATE = 16000


def _encode_wav(pcm_bytes: bytes, rate: int = OUTPUT_RATE) -> bytes:
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm_bytes), b"WAVE", b"fmt ", 16,
        1, 1, rate, rate * 2, 2, 16, b"data", len(pcm_bytes),
    )
    return header + pcm_bytes


class MicCapture:
    """Background mic capture with VAD — same as mic_server.MicApp."""

    def __init__(self):
        self._speaking = False
        self._silence_blocks = 0
        self._turn_buffer = bytearray()
        self._preroll: deque[bytes] = deque(maxlen=PREROLL_BLOCKS)
        self._completed_turn: bytes | None = None
        self._turn_lock = threading.Lock()
        self._mute_until: float = 0.0
        self._mute_lock = threading.Lock()
        self._stream: sd.InputStream | None = None

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=CAPTURE_RATE, channels=1, dtype="int16",
            blocksize=BLOCK_SIZE, callback=self._callback,
        )
        self._stream.start()
        logger.info("Mic started (%dHz -> %dHz)", CAPTURE_RATE, OUTPUT_RATE)

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def flush_audio(self) -> bytes:
        with self._turn_lock:
            if self._completed_turn is None:
                return _encode_wav(b"")
            pcm = self._completed_turn
            self._completed_turn = None
        return _encode_wav(pcm)

    def mute(self, seconds: float) -> None:
        with self._mute_lock:
            self._mute_until = time.monotonic() + seconds
        logger.info("Mic muted %.1fs", seconds)

    def _is_muted(self) -> bool:
        with self._mute_lock:
            return time.monotonic() < self._mute_until

    def _callback(self, indata, frames, time_info, status):
        if status:
            logger.warning("Audio: %s", status)
        if self._is_muted():
            if self._speaking:
                self._speaking = False
                self._turn_buffer.clear()
            self._preroll.clear()
            return

        samples = indata[:, 0].astype(np.float32)
        n_out = int(len(samples) * OUTPUT_RATE / CAPTURE_RATE)
        indices = np.linspace(0, len(samples) - 1, n_out)
        resampled = np.interp(indices, np.arange(len(samples)), samples).astype(np.int16)
        pcm = resampled.tobytes()
        rms = np.sqrt(np.mean(samples ** 2))

        if not self._speaking:
            self._preroll.append(pcm)
            if rms > SPEECH_RMS_THRESHOLD:
                self._speaking = True
                self._silence_blocks = 0
                self._turn_buffer.clear()
                for block in self._preroll:
                    self._turn_buffer.extend(block)
                self._preroll.clear()
        else:
            self._turn_buffer.extend(pcm)
            if rms > SPEECH_RMS_THRESHOLD:
                self._silence_blocks = 0
            else:
                self._silence_blocks += 1
                if self._silence_blocks >= SILENCE_TIMEOUT_BLOCKS:
                    turn_pcm = bytes(self._turn_buffer)
                    duration = len(turn_pcm) / (OUTPUT_RATE * 2)
                    with self._turn_lock:
                        self._completed_turn = turn_pcm
                    logger.info("Speech turn: %.1fs", duration)
                    self._turn_buffer.clear()
                    self._speaking = False
                    self._silence_blocks = 0


class Speaker:
    """Plays PCM16 audio through the laptop speaker."""

    def play_pcm(self, pcm_bytes: bytes, sample_rate: int = PLAYBACK_RATE) -> float:
        if len(pcm_bytes) < 2:
            return 0.0
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        duration = len(samples) / sample_rate
        logger.info("Playing %.1fs audio", duration)
        sd.play(samples, samplerate=sample_rate)
        sd.wait()
        return duration

    def play_wav(self, wav_bytes: bytes) -> float:
        if len(wav_bytes) <= 44:
            return 0.0
        return self.play_pcm(wav_bytes[44:])


class BridgeHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path == "/audio":
            wav = self.server.mic.flush_audio()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
        elif self.path == "/health":
            body = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        if self.path == "/mute":
            try:
                data = json.loads(body)
                seconds = float(data.get("seconds", 0))
            except (json.JSONDecodeError, ValueError):
                self.send_error(400)
                return
            self.server.mic.mute(seconds)
            self.send_response(204)
            self.end_headers()

        elif self.path == "/speak":
            self.server.mic.mute(5.0)
            duration = self.server.speaker.play_wav(body)
            if duration > 0:
                self.server.mic.mute(duration + 0.5)
            resp = json.dumps({"duration": duration}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Laptop mic+speaker bridge")
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()

    mic = MicCapture()
    mic.start()

    speaker = Speaker()

    server = HTTPServer(("0.0.0.0", args.port), BridgeHandler)
    server.mic = mic
    server.speaker = speaker

    logger.info("Bridge running on 0.0.0.0:%d", args.port)
    logger.info("  GET  /audio  — mic input (WAV)")
    logger.info("  POST /speak  — play audio on speaker (WAV body)")
    logger.info("  POST /mute   — pause mic")
    logger.info("  GET  /health — liveness")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()
        server.server_close()
        logger.info("Shutdown")


if __name__ == "__main__":
    main()
