#!/usr/bin/env python3
"""Lerobot hardware bridge — runs under Python 3.12 (conda g1-agent).

Connects to the robot via lerobot UnitreeG1 (ZMQ client — requires
run_g1_server.py --dex3 to be running separately).

Listens on a TCP socket for JSON commands from the ROS nodes
(which run under Python 3.10).

Protocol: one JSON object per line (newline-delimited).
  Request:  {"cmd": "describe"|"execute"|"speak"|"ping", ...}
  Response: {"ok": true|false, "error": "...", ...}

Usage:
    conda activate g1-agent
    source .env
    python holosama_bridge.py [--port 9876] [--robot-ip 192.168.123.164]
"""

import argparse
import json
import logging
import os
import socket
import threading
import time

import numpy as np
from openai import OpenAI
from lerobot.robots.unitree_g1.config_unitree_g1 import UnitreeG1Config
from lerobot.robots.unitree_g1.unitree_g1 import UnitreeG1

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

    def __init__(self, robot_ip: str):
        self._robot_ip = robot_ip
        self._robot: UnitreeG1 | None = None
        self._openai_client: OpenAI | None = None
        self._connected = False

    def connect(self):
        cfg = UnitreeG1Config(
            is_simulation=False,
            robot_ip=self._robot_ip,
            dex3=True,
            controller="HolosomaLocomotionController",
            cameras={},
        )
        self._robot = UnitreeG1(cfg)
        self._robot.connect()
        logger.info("Robot connected (HolosomaLocomotionController)")

        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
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

    def speak(self, text: str) -> float:
        if not self._openai_client:
            return 0.0
        # TODO: integrate AudioClient for on-robot playback (requires DDS)
        logger.info("TTS requested: %s (playback not yet implemented)", text)
        return 0.0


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
    args = parser.parse_args()

    bridge = RobotBridge(args.robot_ip)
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
