#!/usr/bin/env python3
"""Lerobot hardware bridge — runs under Python 3.12 (conda g1-agent).

Connects to the robot via lerobot + unitree_sdk2py, listens on a TCP
socket for JSON commands from the ROS nodes (which run under Python 3.10).

Protocol: one JSON object per line (newline-delimited).
  Request:  {"cmd": "connect"|"execute"|"get_frame"|"speak"|"describe", ...}
  Response: {"ok": true|false, "error": "...", ...}

Usage:
    conda activate g1-agent
    python holosama_bridge.py [--port 9876] [--robot-ip 192.168.123.164]
"""

import argparse
import json
import logging
import socket
import struct
import threading
import time
import base64

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [bridge] %(levelname)s: %(message)s",
)
logger = logging.getLogger("bridge")

DEFAULT_SPEED = 0.3
DEFAULT_ROTATE_SPEED = 0.4

ACTIONS = {
    "walk": "Walk forward continuously at moderate speed",
    "rotate_left": "Rotate in place to the left",
    "rotate_right": "Rotate in place to the right",
    "stop": "Stop all movement and hold position",
}


class RobotBridge:

    def __init__(self, robot_ip: str, camera_port: int, dds_interface: str):
        self._robot_ip = robot_ip
        self._camera_port = camera_port
        self._dds_interface = dds_interface
        self._robot = None
        self._camera = None
        self._audio_client = None
        self._openai_client = None
        self._connected = False

    def connect(self):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        ChannelFactoryInitialize(0, self._dds_interface)

        from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
        from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
        from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1

        cfg = UnitreeG1Config(
            is_simulation=False,
            robot_ip=self._robot_ip,
            dex3=True,
            controller="HolosomaLocomotionController",
            cameras={
                "head_camera": ZMQCameraConfig(
                    server_address=self._robot_ip,
                    port=self._camera_port,
                    camera_name="head_camera",
                    width=640, height=480, fps=30,
                )
            },
        )
        self._robot = UnitreeG1(cfg)
        self._robot.connect()
        logger.info("Robot connected (HolosomaLocomotionController)")

        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
        self._audio_client = AudioClient()
        self._audio_client.SetTimeout(10.0)
        self._audio_client.Init()
        self._audio_client.SetVolume(100)
        logger.info("AudioClient initialized")

        import os
        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=openai_key)
            logger.info("OpenAI TTS client initialized")

        self._connected = True

    def disconnect(self):
        if self._robot:
            self._robot.disconnect()
        self._connected = False
        logger.info("Robot disconnected")

    def execute(self, action: str, params: dict) -> tuple[bool, str]:
        if not self._connected:
            return False, "Not connected"
        if action not in ACTIONS:
            return False, f"Unknown action: {action}"

        try:
            obs = self._robot.get_observation()
            cmd = {}
            for k in self._robot.action_features.keys():
                if k in obs and np.isscalar(obs[k]):
                    cmd[k] = float(obs[k])
                else:
                    cmd[k] = 0.0

            speed = params.get("speed", DEFAULT_SPEED)
            rotate_speed = params.get("rotate_speed", DEFAULT_ROTATE_SPEED)

            if action == "walk":
                cmd["remote.lx"] = 0.0
                cmd["remote.ly"] = speed
                cmd["remote.rx"] = 0.0
                cmd["remote.ry"] = 0.0
            elif action == "rotate_left":
                cmd["remote.lx"] = 0.0
                cmd["remote.ly"] = 0.0
                cmd["remote.rx"] = -rotate_speed
                cmd["remote.ry"] = 0.0
            elif action == "rotate_right":
                cmd["remote.lx"] = 0.0
                cmd["remote.ly"] = 0.0
                cmd["remote.rx"] = rotate_speed
                cmd["remote.ry"] = 0.0
            elif action == "stop":
                cmd["remote.lx"] = 0.0
                cmd["remote.ly"] = 0.0
                cmd["remote.rx"] = 0.0
                cmd["remote.ry"] = 0.0

            self._robot.send_action(cmd)
            return True, ""
        except Exception as e:
            return False, str(e)

    def get_frame(self) -> str | None:
        if not self._connected:
            return None
        try:
            obs = self._robot.get_observation()
            frame = obs.get("head_camera")
            if frame is not None and isinstance(frame, np.ndarray):
                return base64.b64encode(frame.tobytes()).decode()
        except Exception:
            pass
        return None

    def get_frame_shape(self) -> tuple | None:
        if not self._connected:
            return None
        try:
            obs = self._robot.get_observation()
            frame = obs.get("head_camera")
            if frame is not None and isinstance(frame, np.ndarray):
                return frame.shape, frame.dtype.str
        except Exception:
            pass
        return None

    def speak(self, text: str) -> float:
        if not self._openai_client or not self._audio_client:
            return 0.0

        stream_id = str(int(time.time() * 1000))
        total_16k_bytes = 0
        buf = b""
        CHUNK_24K = 48000

        with self._openai_client.audio.speech.with_streaming_response.create(
            model="tts-1", voice="nova", input=text, response_format="pcm",
        ) as response:
            for data in response.iter_bytes():
                buf += data
                while len(buf) >= CHUNK_24K:
                    pcm_16k = _resample_24k_to_16k(buf[:CHUNK_24K])
                    buf = buf[CHUNK_24K:]
                    ret, _ = self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
                    if ret != 0:
                        logger.warning("PlayStream failed: code=%d", ret)
                    total_16k_bytes += len(pcm_16k)
                    time.sleep(len(pcm_16k) / (16000 * 2))

        if len(buf) >= 2:
            pcm_16k = _resample_24k_to_16k(buf)
            self._audio_client.PlayStream("agent_tts", stream_id, pcm_16k)
            total_16k_bytes += len(pcm_16k)
            time.sleep(len(pcm_16k) / (16000 * 2))

        duration = total_16k_bytes / (16000 * 2)
        logger.info("TTS: %s (%.1fs)", text, duration)
        return duration


def _resample_24k_to_16k(pcm_24k: bytes) -> bytes:
    samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
    n_out = int(len(samples) * 16000 / 24000)
    if n_out == 0:
        return b""
    indices = np.linspace(0, len(samples) - 1, n_out)
    resampled = np.interp(indices, np.arange(len(samples)), samples)
    return resampled.astype(np.int16).tobytes()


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

    if cmd == "describe":
        return {
            "ok": True,
            "name": "holosama_controller",
            "description": "HoloSoma locomotion controller for Unitree G1.",
            "actions": list(ACTIONS.keys()),
            "action_descriptions": list(ACTIONS.values()),
        }

    elif cmd == "execute":
        action = req.get("action", "")
        params = req.get("params", {})
        ok, msg = bridge.execute(action, params)
        return {"ok": ok, "error": msg}

    elif cmd == "get_frame":
        info = bridge.get_frame_shape()
        if info is None:
            return {"ok": False, "error": "no frame"}
        shape, dtype = info
        frame_b64 = bridge.get_frame()
        return {"ok": True, "frame": frame_b64, "shape": list(shape), "dtype": dtype}

    elif cmd == "speak":
        text = req.get("text", "")
        duration = bridge.speak(text)
        return {"ok": True, "duration": duration}

    elif cmd == "ping":
        return {"ok": True}

    else:
        return {"ok": False, "error": f"unknown cmd: {cmd}"}


def main():
    parser = argparse.ArgumentParser(description="Lerobot hardware bridge")
    parser.add_argument("--port", type=int, default=9876)
    parser.add_argument("--robot-ip", type=str, default="192.168.123.164")
    parser.add_argument("--camera-port", type=int, default=5555)
    parser.add_argument("--dds-interface", type=str, default="enP8p1s0")
    args = parser.parse_args()

    bridge = RobotBridge(args.robot_ip, args.camera_port, args.dds_interface)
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
        pass
    finally:
        bridge.disconnect()
        srv.close()
        logger.info("Bridge shut down")


if __name__ == "__main__":
    main()
