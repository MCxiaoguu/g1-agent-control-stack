"""Live dashboard: streams camera feed and agent state via WebSocket."""

import asyncio
import base64
import json
import logging
import threading
import time

import cv2
import numpy as np
import zmq
from aiohttp import web

from agent.interaction.robot_interface import CAMERA_PORT, ROBOT_IP

logger = logging.getLogger(__name__)

DASHBOARD_PORT = 8080
BROADCAST_INTERVAL = 0.1


class DashboardServer:
    """Subscribes to ZMQ camera feed and serves a live WebSocket dashboard."""

    def __init__(self, camera_host=ROBOT_IP, camera_port=CAMERA_PORT,
                 dashboard_port=DASHBOARD_PORT, memory=None):
        self._camera_host = camera_host
        self._camera_port = camera_port
        self._dashboard_port = dashboard_port
        self._memory = memory

        self._lock = threading.Lock()
        self._frame_b64: str = ""
        self._objective: str = "Await instruction"
        self._memory_text: str = ""
        self._motion: str = "stop"
        self._speech: str = ""
        self._frame_ts: float = 0.0

        self._ws_clients: set[web.WebSocketResponse] = set()
        self._running = False

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._zmq_camera_thread, daemon=True,
                         name="dashboard-zmq").start()
        threading.Thread(target=self._server_thread, daemon=True,
                         name="dashboard-http").start()

    def stop(self) -> None:
        self._running = False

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

    def _zmq_camera_thread(self):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVHWM, 2)
        sock.setsockopt(zmq.RCVTIMEO, 200)
        sock.connect(f"tcp://{self._camera_host}:{self._camera_port}")
        logger.info("Dashboard ZMQ camera connected to %s:%d",
                    self._camera_host, self._camera_port)

        while self._running:
            try:
                msg = sock.recv_string()
                data = json.loads(msg)
                frame_b64 = data.get("images", {}).get("head_camera", "")
                if frame_b64:
                    img_bytes = base64.b64decode(frame_b64)
                    frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        _, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        frame_b64 = base64.b64encode(buf).decode("utf-8")
                    with self._lock:
                        self._frame_b64 = frame_b64
                        self._frame_ts = time.time()
            except zmq.Again:
                continue
            except Exception:
                logger.debug("ZMQ camera read error", exc_info=True)
                time.sleep(0.1)

        sock.close()
        ctx.term()

    def _get_payload(self) -> str:
        with self._lock:
            payload = {
                "frame": self._frame_b64,
                "objective": self._objective,
                "memory": self._memory_text,
                "motion": self._motion,
                "speech": self._speech,
                "ts": self._frame_ts,
            }

        if self._memory is not None:
            subtasks = self._memory.get("subtasks")
            active = self._memory.get("active_subtask")
            conversation = self._memory.get("conversation")
            payload["subtasks"] = [
                {"description": st.description, "status": st.status,
                 "completion_hint": st.completion_hint}
                for st in subtasks
            ] if subtasks else []
            payload["active_subtask"] = active.description if active else None
            payload["conversation"] = conversation[-10:] if conversation else []
            payload["memory_md"] = self._memory.to_prompt_text()

        return json.dumps(payload)

    async def _ws_handler(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self._ws_clients.add(ws)
        logger.info("Dashboard client connected (%d total)", len(self._ws_clients))
        try:
            async for _ in ws:
                pass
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
        return web.Response(text=_HTML, content_type="text/html")

    async def _run_app(self):
        app = web.Application()
        app.router.add_get("/", self._index_handler)
        app.router.add_get("/ws", self._ws_handler)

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


_HTML = """\
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 Agent</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#111;color:#eee;font-family:'SF Mono','Fira Code','Cascadia Code',monospace;height:100vh;display:flex;flex-direction:column}
header{padding:12px 20px;background:#1a1a1a;border-bottom:1px solid #333;display:flex;align-items:center;gap:12px}
header h1{font-size:16px;font-weight:600}
.dot{width:8px;height:8px;border-radius:50%;background:#f44;animation:pulse 2s infinite}
.dot.on{background:#4f4}
@keyframes pulse{50%{opacity:.5}}
.content{flex:1;display:flex;gap:16px;padding:16px;overflow:hidden}
.cam-panel{flex:2;position:relative;min-width:0;display:flex;align-items:center;justify-content:center;background:#181818;border-radius:8px}
.cam-panel img{max-width:100%;max-height:100%;object-fit:contain;border-radius:8px}
.cam-panel .placeholder{color:#555;font-size:14px;position:absolute}
.info{flex:1;display:flex;flex-direction:column;gap:12px;min-width:260px;max-width:420px;overflow-y:auto}
.card{background:#1a1a1a;border:1px solid #333;border-radius:8px;padding:14px}
.card h3{font-size:11px;text-transform:uppercase;letter-spacing:1px;color:#888;margin-bottom:8px}
.card p,.card pre{font-size:13px;line-height:1.5;word-wrap:break-word;white-space:pre-wrap}
.badge{display:inline-block;padding:4px 12px;border-radius:4px;font-size:14px;font-weight:600;text-transform:uppercase}
.m-stop{background:#333;color:#888}
.m-walk{background:#1a3a1a;color:#4f4}
.m-rotate_left{background:#1a1a3a;color:#88f}
.m-rotate_right{background:#3a1a3a;color:#f8f}
.subtask{padding:4px 0;font-size:12px;border-bottom:1px solid #222}
.subtask.active{color:#4f4;font-weight:bold}
.subtask.done{color:#888;text-decoration:line-through}
.subtask.failed{color:#f44;text-decoration:line-through}
.subtask.preempted{color:#fa0}
.conv-turn{padding:3px 0;font-size:12px}
.conv-turn .role{font-weight:bold;color:#888}
.conv-turn .role.user{color:#4af}
.conv-turn .role.model{color:#af4}
.mem-md{max-height:200px;overflow-y:auto}
</style>
</head>
<body>
<header>
  <div class="dot" id="dot"></div>
  <h1>G1 Agent</h1>
</header>
<div class="content">
  <div class="cam-panel">
    <img id="cam" style="display:none" alt="Camera">
    <span class="placeholder" id="ph">Waiting for camera&hellip;</span>
  </div>
  <div class="info">
    <div class="card">
      <h3>Motion</h3>
      <span class="badge m-stop" id="motion">stop</span>
    </div>
    <div class="card">
      <h3>Objective</h3>
      <p id="obj">Await instruction</p>
    </div>
    <div class="card">
      <h3>Active Subtask</h3>
      <p id="active-subtask">&mdash;</p>
    </div>
    <div class="card">
      <h3>Subtask Pool</h3>
      <div id="subtasks"></div>
    </div>
    <div class="card">
      <h3>Last Speech</h3>
      <p id="speech">&mdash;</p>
    </div>
    <div class="card">
      <h3>Conversation (last 10)</h3>
      <div id="conversation"></div>
    </div>
    <div class="card mem-md">
      <h3>Memory (prompt)</h3>
      <pre id="mem-md">&mdash;</pre>
    </div>
  </div>
</div>
<script>
const cam=document.getElementById('cam'),ph=document.getElementById('ph');
const mot=document.getElementById('motion'),obj=document.getElementById('obj');
const spk=document.getElementById('speech');
const activeSt=document.getElementById('active-subtask');
const subtasksEl=document.getElementById('subtasks');
const convEl=document.getElementById('conversation');
const memMd=document.getElementById('mem-md');
const dot=document.getElementById('dot');
let ws;
function connect(){
  ws=new WebSocket('ws://'+location.host+'/ws');
  ws.onopen=()=>{dot.classList.add('on')};
  ws.onclose=()=>{dot.classList.remove('on');setTimeout(connect,1000)};
  ws.onerror=()=>ws.close();
  ws.onmessage=(e)=>{
    const d=JSON.parse(e.data);
    if(d.frame){cam.src='data:image/jpeg;base64,'+d.frame;cam.style.display='block';ph.style.display='none'}
    mot.textContent=d.motion;mot.className='badge m-'+d.motion;
    obj.textContent=d.objective||'\\u2014';
    spk.textContent=d.speech||'\\u2014';
    activeSt.textContent=d.active_subtask||'\\u2014';
    if(d.subtasks&&d.subtasks.length){
      subtasksEl.innerHTML=d.subtasks.map(s=>
        '<div class="subtask '+s.status+'">['+ s.status+'] '+s.description+'</div>'
      ).join('');
    }else{subtasksEl.innerHTML='<span style="color:#555">none</span>'}
    if(d.conversation&&d.conversation.length){
      convEl.innerHTML=d.conversation.map(t=>
        '<div class="conv-turn"><span class="role '+t.role+'">'+t.role+':</span> '+t.text+'</div>'
      ).join('');
    }else{convEl.innerHTML='<span style="color:#555">none</span>'}
    if(d.memory_md){memMd.textContent=d.memory_md}
  };
}
connect();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="G1 Agent Dashboard (standalone)")
    parser.add_argument("--camera-host", default=ROBOT_IP)
    parser.add_argument("--camera-port", type=int, default=CAMERA_PORT)
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    server = DashboardServer(camera_host=args.camera_host,
                             camera_port=args.camera_port,
                             dashboard_port=args.port)
    server.start()
    print(f"Dashboard running at http://0.0.0.0:{args.port}")
    print("Press Ctrl+C to stop")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()
