#!/usr/bin/env python3
"""Remote microphone server for the G1 agent.

Uses OpenAI Realtime API for streaming transcription with built-in VAD
and noise reduction. Serves transcripts over HTTP for the G1 agent to fetch.

Usage:
    OPENAI_API_KEY=sk-... python mic_server.py [--port 8089]

Endpoints:
    GET  /transcript  — returns and clears transcript buffer
    POST /mute        — pauses recording for N seconds
    GET  /health      — liveness check

Dependencies (Mac):
    pip install sounddevice numpy websockets
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import sounddevice as sd
import websockets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("mic_server")

REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-transcribe"
SAMPLE_RATE = 24000  # Realtime API requires 24kHz
BLOCK_SIZE = 2400  # 100ms chunks at 24kHz


class MicApp:
    """Streams audio to OpenAI Realtime API, buffers transcripts."""

    def __init__(self, openai_api_key: str):
        self._api_key = openai_api_key
        self._audio_queue: queue.Queue[bytes] = queue.Queue()

        self._transcript: list[list] = []  # [[timestamp, text], ...]
        self._transcript_lock = threading.Lock()
        self._epoch = time.monotonic()

        self._terminate_requested = False
        self._stop = False

        self._mute_until: float = 0.0
        self._mute_lock = threading.Lock()

        self._stream: sd.InputStream | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop = False

        # Start audio input stream (callback-based, continuous)
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=self._audio_callback,
        )
        self._stream.start()
        logger.info("Audio stream started (%dHz, %d-sample blocks)", SAMPLE_RATE, BLOCK_SIZE)

        # Start async thread for WebSocket
        self._thread = threading.Thread(target=self._run_async, daemon=True, name="realtime-ws")
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("Stopped")

    def flush_transcript(self) -> tuple[list[list], bool]:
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

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice for each audio block. Enqueues raw PCM."""
        if status:
            logger.warning("Audio status: %s", status)
        if not self._is_muted():
            self._audio_queue.put(bytes(indata))

    def _run_async(self) -> None:
        asyncio.run(self._websocket_loop())

    async def _websocket_loop(self) -> None:
        """Connect to Realtime API, reconnect on failure."""
        while not self._stop:
            try:
                logger.info("Connecting to OpenAI Realtime API...")
                async with websockets.connect(
                    REALTIME_URL,
                    additional_headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "OpenAI-Beta": "realtime=v1",
                    },
                ) as ws:
                    # Wait for session.created
                    event = json.loads(await ws.recv())
                    if event.get("type") == "session.created":
                        logger.info("Realtime session created")

                    # Configure session for transcription with VAD + noise reduction
                    await ws.send(json.dumps({
                        "type": "session.update",
                        "session": {
                            "input_audio_transcription": {
                                "model": "gpt-4o-transcribe",
                                "language": "en",
                            },
                            "turn_detection": {
                                "type": "server_vad",
                                "threshold": 0.5,
                                "prefix_padding_ms": 300,
                                "silence_duration_ms": 500,
                            },
                            "input_audio_noise_reduction": {
                                "type": "near_field",
                            },
                        },
                    }))

                    # Run send and receive concurrently
                    await asyncio.gather(
                        self._send_audio(ws),
                        self._receive_events(ws),
                    )
            except Exception:
                if not self._stop:
                    logger.warning("WebSocket disconnected, reconnecting in 2s...", exc_info=True)
                    await asyncio.sleep(2)

    async def _send_audio(self, ws) -> None:
        """Read audio from queue, base64-encode, send to WebSocket."""
        loop = asyncio.get_event_loop()
        while not self._stop:
            try:
                data = await loop.run_in_executor(
                    None, lambda: self._audio_queue.get(timeout=0.1)
                )
                encoded = base64.b64encode(data).decode()
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": encoded,
                }))
            except queue.Empty:
                continue

    async def _receive_events(self, ws) -> None:
        """Receive transcription events from WebSocket."""
        async for message in ws:
            event = json.loads(message)
            event_type = event.get("type", "")

            if event_type == "conversation.item.input_audio_transcription.completed":
                text = event.get("transcript", "").strip()
                if not text:
                    continue

                logger.info('[transcription] "%s"', text)

                if "terminate" in text.lower():
                    self._terminate_requested = True
                    logger.info("Terminate keyword detected")

                with self._transcript_lock:
                    rel_time = time.monotonic() - self._epoch
                    self._transcript.append([rel_time, text])

            elif event_type == "error":
                logger.error("Realtime API error: %s", event.get("error", {}))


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
        pass


def main():
    parser = argparse.ArgumentParser(description="Remote mic server for G1 agent")
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Error: OPENAI_API_KEY environment variable not set")

    app = MicApp(openai_api_key=api_key)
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
