#!/usr/bin/env python3
"""Lerobot hardware bridge — runs under Python 3.12 (conda g1-agent).

Connects to the robot via lerobot UnitreeG1 (ZMQ client — requires
run_g1_server.py --dex3 to be running separately) and exposes a
TCP JSON protocol for ROS nodes (which run under Python 3.10).

Protocol: one JSON object per line (newline-delimited).
  Request:  {"cmd": "...", ...}
  Response: {"ok": true|false, ...}

Commands:
  ping                           -> {"ok": true}
  describe                       -> {name, description, actions, ...}
  execute   {action, params}     -> {ok, error}
  locomotion {lx, ly, rx, ry}   -> {ok, error}
  speak     {text}               -> {ok, duration}

Usage:
    conda activate g1-agent
    source .env
    python lerobot_bridge.py [--port 9876] [--robot-ip 192.168.123.164]
"""

import argparse
import json
import logging
import os
import socket
import threading
import time

import numpy as np
from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1
from openai import OpenAI
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [bridge] %(levelname)s: %(message)s",
)
logger = logging.getLogger("bridge")

DEFAULT_SPEED = 0.3
DEFAULT_ROTATE_SPEED = 0.4

NAMED_ACTIONS = {
    "walk": "Walk forward continuously at moderate speed",
    "rotate_left": "Rotate in place to the left",
    "rotate_right": "Rotate in place to the right",
    "stop": "Stop all movement and hold position",
}


class RobotBridge:

    def __init__(
        self,
        robot_ip: str,
        loco_controller: str = "HolosamaLocomotionController",
        dds_interface: str = "enP8p1s0",
    ):
        self._robot_ip = robot_ip
        self._loco_controller = loco_controller
        self._dds_interface = dds_interface

        self._robot = None
        self._audio_client: AudioClient | None = None
        self._openai_client: OpenAI | None = None
        self._connected = False

    def connect(self) -> None:
        if self._dds_interface:
            ChannelFactoryInitialize(0, self._dds_interface)
        else:
            ChannelFactoryInitialize(0)

        cfg = UnitreeG1Config(
            is_simulation=False,
            robot_ip=self._robot_ip,
            dex3=True,
            controller=self._loco_controller,
            cameras={},
        )
        self._robot = UnitreeG1(cfg)
        self._robot.connect()
        self.send_locomotion_command(0.0, 0.0, 0.0, 0.0)
        logger.info("Lerobot UnitreeG1 connected (%s)", self._loco_controller)

        self._audio_client = AudioClient()
        self._audio_client.SetTimeout(10.0)
        self._audio_client.Init()
        self._audio_client.SetVolume(100)
        logger.info("AudioClient initialized via DDS")

        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            self._openai_client = OpenAI(api_key=openai_key)
            logger.info("OpenAI TTS client initialized")

        self._connected = True

    def disconnect(self) -> None:
        if self._robot is not None:
            self._robot.disconnect()
        self._connected = False
        logger.info("Robot disconnected")

    # --- locomotion ---

    def send_locomotion_command(self, lx: float, ly: float, rx: float, ry: float) -> None:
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

    def execute_named_action(self, action: str, params: dict) -> tuple[bool, str]:
        if not self._connected:
            return False, "Not connected"
        if action not in NAMED_ACTIONS:
            return False, f"Unknown action: {action}"

        try:
            speed = params.get("speed", DEFAULT_SPEED)
            rotate_speed = params.get("rotate_speed", DEFAULT_ROTATE_SPEED)

            if action == "walk":
                self.send_locomotion_command(0.0, speed, 0.0, 0.0)
            elif action == "rotate_left":
                self.send_locomotion_command(0.0, 0.0, -rotate_speed, 0.0)
            elif action == "rotate_right":
                self.send_locomotion_command(0.0, 0.0, rotate_speed, 0.0)
            elif action == "stop":
                self.send_locomotion_command(0.0, 0.0, 0.0, 0.0)

            return True, ""
        except Exception as e:
            return False, str(e)

    # --- TTS ---

    def speak(self, text: str) -> float:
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


# --- TCP server ---


def handle_client(conn: socket.socket, bridge: RobotBridge):
    buf = b""
    with conn:
        while True:
            try:
                data = conn.recv(4096)
            except ConnectionResetError:
                break
            if not data:
                break
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    req = json.loads(line)
                except json.JSONDecodeError:
                    conn.sendall(json.dumps({"ok": False, "error": "bad json"}).encode() + b"\n")
                    continue
                resp = dispatch(req, bridge)
                conn.sendall(json.dumps(resp).encode() + b"\n")


def dispatch(req: dict, bridge: RobotBridge) -> dict:
    cmd = req.get("cmd", "")

    if cmd == "ping":
        return {"ok": True}

    elif cmd == "describe":
        return {
            "ok": True,
            "name": "lerobot_controller",
            "description": "Lerobot robot controller.",
            "actions": list(NAMED_ACTIONS.keys()),
            "action_descriptions": list(NAMED_ACTIONS.values()),
        }

    elif cmd == "execute":
        action = req.get("action", "")
        params = req.get("params", {})
        ok, msg = bridge.execute_named_action(action, params)
        return {"ok": ok, "error": msg}

    elif cmd == "locomotion":
        try:
            lx = float(req.get("lx", 0.0))
            ly = float(req.get("ly", 0.0))
            rx = float(req.get("rx", 0.0))
            ry = float(req.get("ry", 0.0))
            bridge.send_locomotion_command(lx, ly, rx, ry)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    elif cmd == "speak":
        text = req.get("text", "")
        duration = bridge.speak(text)
        return {"ok": True, "duration": duration}

    else:
        return {"ok": False, "error": f"unknown cmd: {cmd}"}


def main():
    parser = argparse.ArgumentParser(description="Lerobot hardware bridge")
    parser.add_argument("--port", type=int, default=9876)
    parser.add_argument("--robot-ip", type=str, default="192.168.123.164")
    parser.add_argument("--loco-controller", type=str, default="GrootLocomotionController")
    parser.add_argument("--dds-interface", type=str, default="enP8p1s0")
    args = parser.parse_args()

    bridge = RobotBridge(
        robot_ip=args.robot_ip,
        loco_controller=args.loco_controller,
        dds_interface=args.dds_interface,
    )
    bridge.connect()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(4)
    logger.info("Bridge listening on 127.0.0.1:%d", args.port)

    try:
        while True:
            conn, addr = srv.accept()
            logger.info("Client connected from %s", addr)
            threading.Thread(target=handle_client, args=(conn, bridge), daemon=True).start()
    except KeyboardInterrupt:
        logger.info("Ctrl+C received — stopping robot and holding position")
        bridge.send_locomotion_command(0.0, 0.0, 0.0, 0.0)

        try:
            input("\nRobot holding. Press ENTER to disconnect (WARNING: robot will collapse)...")
        except (KeyboardInterrupt, EOFError):
            pass

    bridge.disconnect()
    srv.close()
    logger.info("Bridge shut down")


if __name__ == "__main__":
    main()
