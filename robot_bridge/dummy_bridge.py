#!/usr/bin/env python3
"""Dummy bridge — simulated robot for testing without hardware.

Same TCP JSON protocol as lerobot_bridge.py. Simulates a 2-room
environment (hallway + kitchen) with landmarks and position tracking.

Usage:
    python dummy_bridge.py [--port 9876]
"""

import argparse
import json
import logging
import math
import socket
import threading
import time

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [dummy-bridge] %(levelname)s: %(message)s",
)
logger = logging.getLogger("dummy-bridge")

POSITION_STEP = 0.05
YAW_STEP = 2.0
VISIBILITY_RADIUS = 0.6

NAMED_ACTIONS = {
    "walk": "Walk forward continuously at moderate speed",
    "rotate_left": "Rotate in place to the left",
    "rotate_right": "Rotate in place to the right",
    "stop": "Stop all movement and hold position",
}

LANDMARKS = [
    (0.0,  0.3, 0.0,  0.15, "charging_station",   "wall-mounted charging dock, green LED on"),
    (0.0,  0.5, 0.8,  0.25, "coat_rack",           "wooden coat rack with two jackets"),
    (0.2,  0.8, -0.5, 0.50, "shoe_shelf",           "metal shelf, three pairs of shoes"),
    (0.4,  1.0, 0.0,  0.70, "hallway_painting",     "framed landscape painting on left wall"),
    (0.6,  1.2, 0.6,  0.90, "side_table",           "small round table with a vase"),
    (0.8,  1.5, 0.0,  1.20, "hallway_door_frame",   "open wooden doorway to kitchen"),
    (1.2,  1.8, -0.4, 1.50, "fire_extinguisher",    "red extinguisher mounted on wall"),
    (1.4,  2.0, 0.3,  1.70, "kitchen_entrance_mat", "rubber floor mat, 'Welcome' text"),
    (1.6,  2.4, -0.6, 2.00, "refrigerator",         "stainless steel fridge, magnets on door"),
    (1.8,  2.6, 0.0,  2.20, "kitchen_counter",      "granite counter, red ball sitting on it"),
    (2.0,  2.8, 0.7,  2.40, "sink",                 "double basin sink, faucet dripping"),
    (2.2,  3.0, -0.3, 2.60, "stove",                "gas stove, 4 burners, all off"),
    (2.4,  3.2, 0.4,  2.80, "kitchen_window",       "window above sink, garden view outside"),
    (2.0,  3.0, -0.8, 2.50, "trash_can",            "stainless steel pedal bin, lid closed"),
    (1.8,  2.5, 0.5,  2.10, "dish_rack",            "plastic dish rack with plates drying"),
]

WORLD_EVENTS = [
    (20.0, "add_landmark",
     (0.0, 1.0, 0.2, 0.60, "cat", "orange tabby cat sitting in the middle of the hallway")),
    (45.0, "add_landmark",
     (0.8, 1.5, -0.2, 1.15, "package", "brown cardboard box blocking part of the doorway")),
    (60.0, "move_landmark", ("kitchen_counter",
     "granite counter, the red ball is no longer here — counter is empty")),
    (70.0, "add_landmark",
     (0.4, 1.0, 0.6, 0.90, "ball_on_side_table",
      "red ball sitting on the side table in the hallway")),
    (85.0, "remove_landmark", "cat"),
]


class WorldState:

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.active_landmarks = list(LANDMARKS)
        self.current_motion = "stop"
        self.cmd_count = 0
        self.lock = threading.Lock()

    def apply_locomotion(self, lx: float, ly: float, rx: float, ry: float):
        with self.lock:
            self.y += POSITION_STEP * ly
            self.x += POSITION_STEP * lx
            self.yaw += YAW_STEP * rx
            self.cmd_count += 1


class DummyBridge:

    def __init__(self):
        self._world = WorldState()
        self._connected = True
        self._velocity = [0.0, 0.0, 0.0, 0.0]
        self._vel_lock = threading.Lock()
        self._stop_event = threading.Event()
        threading.Thread(target=self._controller_loop, daemon=True).start()

    @property
    def world(self):
        return self._world

    def _controller_loop(self):
        """Simulates lerobot's _controller_loop — applies held velocity at ~50Hz."""
        while not self._stop_event.is_set():
            with self._vel_lock:
                lx, ly, rx, ry = self._velocity
            if lx != 0.0 or ly != 0.0 or rx != 0.0 or ry != 0.0:
                self._world.apply_locomotion(lx, ly, rx, ry)
            time.sleep(0.02)

    def execute_named_action(self, action: str, params: dict) -> tuple[bool, str]:
        if action not in NAMED_ACTIONS:
            return False, f"Unknown action: {action}"

        prev = self._world.current_motion
        if action != prev:
            logger.info(">>> MOTION CHANGE: %s → %s", prev, action)
        self._world.current_motion = action

        speed = params.get("speed", 0.3)
        rotate_speed = params.get("rotate_speed", 0.4)
        with self._vel_lock:
            if action == "walk":
                self._velocity = [0.0, speed, 0.0, 0.0]
            elif action == "rotate_left":
                self._velocity = [0.0, 0.0, -rotate_speed, 0.0]
            elif action == "rotate_right":
                self._velocity = [0.0, 0.0, rotate_speed, 0.0]
            elif action == "stop":
                self._velocity = [0.0, 0.0, 0.0, 0.0]
        return True, ""

    def speak(self, text: str) -> float:
        logger.info("[SPEAK] %s", text)
        return 0.1

    def get_camera_frame(self) -> np.ndarray:
        with self._world.lock:
            y, yaw = self._world.y, self._world.yaw
            landmarks = list(self._world.active_landmarks)

        room = "HALLWAY" if y < 1.3 else "KITCHEN"
        visible = [(lm[4], lm[5]) for lm in landmarks if lm[0] <= y <= lm[1]]

        if abs(yaw) > 90:
            direction = "facing back toward hallway" if y > 1.3 else "facing starting position"
        elif y < 1.3:
            direction = "facing toward kitchen doorway"
        else:
            direction = "inside kitchen"

        lines = [f"{room} - {direction}"]
        if visible:
            lines.append("Visible: " + ", ".join(lm[0].replace("_", " ") for lm in visible[:4]))
            for label, detail in visible[:4]:
                lines.append(f"  {label.replace('_', ' ')}: {detail}")

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)
        y_off = 50
        for line in lines:
            scale = 0.9 if line.startswith("  ") else 1.1
            color = (180, 180, 180) if line.startswith("  ") else (220, 220, 220)
            cv2.putText(frame, line.strip(), (20, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
            y_off += int(40 * scale)
        return frame

    def disconnect(self):
        self._stop_event.set()
        self._connected = False
        logger.info("Dummy robot disconnected")


def world_event_scheduler(world: WorldState, start_time: float, stop_event: threading.Event):
    remaining = list(WORLD_EVENTS)
    while remaining and not stop_event.is_set():
        delay, event_type, data = remaining[0]
        wait = delay - (time.monotonic() - start_time)
        if wait > 0:
            stop_event.wait(wait)
            if stop_event.is_set():
                break
        remaining.pop(0)

        with world.lock:
            if event_type == "add_landmark":
                world.active_landmarks.append(data)
                logger.info("[WORLD] appeared: %s — %s", data[4], data[5])
            elif event_type == "remove_landmark":
                world.active_landmarks = [lm for lm in world.active_landmarks if lm[4] != data]
                logger.info("[WORLD] removed: %s", data)
            elif event_type == "move_landmark":
                label, new_detail = data
                for i, lm in enumerate(world.active_landmarks):
                    if lm[4] == label:
                        world.active_landmarks[i] = (lm[0], lm[1], lm[2], lm[3], lm[4], new_detail)
                        break
                logger.info("[WORLD] changed: %s → %s", label, new_detail[:60])


def status_printer(world: WorldState, start_time: float, stop_event: threading.Event):
    prev_count = 0
    while not stop_event.is_set():
        stop_event.wait(2.0)
        if stop_event.is_set():
            break
        with world.lock:
            room = "HALLWAY" if world.y < 1.3 else "KITCHEN"
            motion = world.current_motion
            x, y, yaw = world.x, world.y, world.yaw
            count = world.cmd_count
        elapsed = time.monotonic() - start_time
        cmds_since = count - prev_count
        prev_count = count
        motion_indicator = {
            "walk": "▶ WALK",
            "rotate_left": "↺ ROT_L",
            "rotate_right": "↻ ROT_R",
            "stop": "■ STOP",
        }.get(motion, motion)
        logger.info(
            "[%5.0fs] %-10s │ %s (%.2f, %.2f, %.1f°) │ %d cmds/2s",
            elapsed, motion_indicator, room, x, y, yaw, cmds_since,
        )


# --- TCP server (same protocol as lerobot_bridge.py) ---

def handle_client(conn: socket.socket, bridge: DummyBridge):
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


def dispatch(req: dict, bridge: DummyBridge) -> dict:
    cmd = req.get("cmd", "")

    if cmd == "ping":
        return {"ok": True}

    elif cmd == "describe":
        return {
            "ok": True,
            "name": "dummy_controller",
            "description": "Simulated robot for testing. 2-room environment with landmarks.",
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
    parser = argparse.ArgumentParser(description="Dummy bridge for testing without hardware")
    parser.add_argument("--port", type=int, default=9876)
    args = parser.parse_args()

    bridge = DummyBridge()
    stop_event = threading.Event()
    start_time = time.monotonic()

    threading.Thread(
        target=world_event_scheduler,
        args=(bridge.world, start_time, stop_event),
        daemon=True,
    ).start()

    threading.Thread(
        target=status_printer,
        args=(bridge.world, start_time, stop_event),
        daemon=True,
    ).start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(4)
    logger.info("Dummy bridge listening on 127.0.0.1:%d", args.port)
    logger.info("World: hallway (0-1.3m) + kitchen (1.3-3.0m), %d landmarks", len(LANDMARKS))

    try:
        while True:
            conn, addr = srv.accept()
            logger.info("Client connected from %s", addr)
            threading.Thread(target=handle_client, args=(conn, bridge), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        bridge.disconnect()
        srv.close()
        logger.info("Dummy bridge shut down")


if __name__ == "__main__":
    main()
