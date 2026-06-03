"""Live dashboard: streams camera feed and agent state via WebSocket.

Bidirectional WebSocket protocol:
  Server -> Client:  JSON state broadcast every BROADCAST_INTERVAL seconds.
  Client -> Server:  JSON commands:
    {"cmd": "start"}                              -- start agent loop
    {"cmd": "stop"}                               -- stop agent loop
    {"cmd": "user_input", "text": ...}            -- inject user command
    {"cmd": "click", "u": int, "v": int,
     "angle_deg": float}                          -- manual click-to-pose
    {"cmd": "set_mode", "mode": "agent"|"manual"} -- switch control mode
    {"cmd": "teleop", "vx", "vy", "vyaw"}         -- manual base velocity (WASD/QE)
    {"cmd": "teleop_enable"|"teleop_disable"}     -- take / release manual teleop
"""

import asyncio
import base64
import json
import logging
import pathlib
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np
from aiohttp import web

logger = logging.getLogger(__name__)

DASHBOARD_PORT = 8080
BROADCAST_INTERVAL = 0.1

_DASHBOARD_DIR = pathlib.Path(__file__).resolve().parents[3] / "dashboard"
_DASHBOARD_HTML = (_DASHBOARD_DIR / "dashboard.html").read_text()

CommandCallback = Callable[[str, str], None]


class DashboardServer:
    """Serves a live WebSocket dashboard with camera frames pushed from the agent.

    Accepts commands from browser clients and dispatches them via the
    registered command callback.
    """

    def __init__(self, dashboard_port=DASHBOARD_PORT, memory=None,
                 command_callback: CommandCallback | None = None):
        self._dashboard_port = dashboard_port
        self._memory = memory
        self._command_callback = command_callback

        self._lock = threading.Lock()
        self._frame_b64: str = ""
        self._objective: str = "Await instruction"
        self._memory_text: str = ""
        self._motion: str = "stop"
        self._speech: str = ""
        self._frame_ts: float = 0.0
        self._agent_running: bool = False
        self._mode: str = "agent"

        self._nav_overlay: tuple[int, int, str] | None = None

        self._ws_clients: set[web.WebSocketResponse] = set()
        self._running = False

    def set_command_callback(self, callback: CommandCallback) -> None:
        self._command_callback = callback

    def set_agent_running(self, running: bool) -> None:
        with self._lock:
            self._agent_running = running

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._server_thread, daemon=True,
                         name="dashboard-http").start()

    def stop(self) -> None:
        self._running = False

    def set_nav_overlay(self, px: int, py: int, label: str) -> None:
        with self._lock:
            self._nav_overlay = (px, py, label)

    def clear_nav_overlay(self) -> None:
        with self._lock:
            self._nav_overlay = None

    def update_frame(self, frame: np.ndarray) -> None:
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        with self._lock:
            overlay = self._nav_overlay
        if overlay is not None:
            px, py, label = overlay
            h, w = bgr.shape[:2]
            if 0 <= px < w and 0 <= py < h:
                color = (0, 255, 0)
                cv2.drawMarker(bgr, (px, py), color, cv2.MARKER_CROSS, 30, 3)
                cv2.circle(bgr, (px, py), 18, color, 2)
                cv2.putText(bgr, label, (px + 22, py - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf).decode("utf-8")
        with self._lock:
            self._frame_b64 = b64
            self._frame_ts = time.time()

    def update_state(self, motion: str, objective: str | None = None,
                     memory: str | None = None, speech: str | None = None) -> None:
        with self._lock:
            self._motion = motion
            if objective is not None:
                self._objective = objective
            if memory is not None:
                self._memory_text = memory
            if speech is not None:
                self._speech = speech

    def _get_payload(self) -> str:
        with self._lock:
            payload = {
                "frame": self._frame_b64,
                "objective": self._objective,
                "memory": self._memory_text,
                "motion": self._motion,
                "speech": self._speech,
                "ts": self._frame_ts,
                "running": self._agent_running,
                "mode": self._mode,
            }

        if self._memory is not None:
            subtasks = self._memory.get("subtasks")
            active = self._memory.get("active_subtask")
            conversation = self._memory.get("conversation")
            action_history = self._memory.get("action_history")
            slam = self._memory.get("slam")

            payload["subtasks"] = [
                {"description": st.description, "status": st.status,
                 "completion_hint": st.completion_hint}
                for st in subtasks
            ] if subtasks else []
            payload["active_subtask"] = active.description if active else None
            payload["conversation"] = conversation[-10:] if conversation else []
            payload["memory_md"] = self._memory.to_prompt_text()
            payload["mem_objective"] = self._memory.get("objective")
            payload["mem_status"] = self._memory.get("status")
            payload["mem_context"] = self._memory.get("context")
            payload["action_history"] = [
                {"motion": r.motion, "outcome": r.outcome}
                for r in action_history
            ] if action_history else []
            payload["slam"] = (
                {"x": round(slam.x, 2), "y": round(slam.y, 2),
                 "yaw": round(slam.yaw, 1)}
                if slam else None
            )
            if self._memory.slam_store is not None:
                tiers = self._memory.slam_store.get_labels_by_tier()
                payload["known_objects"] = {
                    tier: labels for tier, labels in tiers.items() if labels
                }

        return json.dumps(payload)

    def _handle_client_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Dashboard: invalid JSON from client: %s", raw[:120])
            return

        cmd = msg.get("cmd", "")

        if cmd == "set_mode":
            mode = msg.get("mode", "")
            if mode in ("agent", "manual"):
                with self._lock:
                    self._mode = mode
                logger.info("Dashboard: mode set to %s", mode)
            return

        if cmd == "click":
            u = msg.get("u", 0)
            v = msg.get("v", 0)
            angle_deg = msg.get("angle_deg", 0.0)
            text = json.dumps({"u": u, "v": v, "angle_deg": angle_deg})
            if self._command_callback is not None:
                self._command_callback("click", text)
            return

        if cmd == "teleop":
            payload = json.dumps({
                "vx": float(msg.get("vx", 0.0)),
                "vy": float(msg.get("vy", 0.0)),
                "vyaw": float(msg.get("vyaw", 0.0)),
            })
            if self._command_callback is not None:
                self._command_callback("teleop", payload)
            return

        text = msg.get("text", "")
        if self._command_callback is not None:
            self._command_callback(cmd, text)
        else:
            logger.warning("Dashboard: no command callback, dropping cmd=%s", cmd)

    async def _ws_handler(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self._ws_clients.add(ws)
        logger.info("Dashboard client connected (%d total)", len(self._ws_clients))
        try:
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    self._handle_client_message(msg.data)
        finally:
            self._ws_clients.discard(ws)
            logger.info("Dashboard client disconnected (%d remaining)",
                        len(self._ws_clients))
        return ws

    async def _broadcast_loop(self):
        while self._running:
            if self._ws_clients:
                payload = self._get_payload()
                dead = set()
                for ws in list(self._ws_clients):
                    try:
                        await ws.send_str(payload)
                    except Exception:
                        dead.add(ws)
                self._ws_clients -= dead
            await asyncio.sleep(BROADCAST_INTERVAL)

    async def _index_handler(self, request):
        return web.Response(text=_DASHBOARD_HTML, content_type="text/html")

    async def _run_app(self):
        app = web.Application()
        app.router.add_get("/", self._index_handler)
        app.router.add_get("/ws", self._ws_handler)
        app.router.add_static("/vendor", _DASHBOARD_DIR / "vendor")

        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self._dashboard_port)
        await site.start()
        logger.info("Dashboard at http://0.0.0.0:%d", self._dashboard_port)

        await self._broadcast_loop()

    def _server_thread(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._run_app())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="G1 Agent Dashboard (standalone)")
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    server = DashboardServer(dashboard_port=args.port)
    server.start()
    print(f"Dashboard running at http://0.0.0.0:{args.port}")
    print("Press Ctrl+C to stop")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()
