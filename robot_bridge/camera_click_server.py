#!/usr/bin/env python3
"""Web server that displays the live camera feed and lets the user click+drag to send pixel+angle commands."""

import argparse
import json
import threading

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Vector3Stamped
from http.server import HTTPServer, BaseHTTPRequestHandler
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Header


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Camera Click</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #1a1a1a; display: flex; justify-content: center; align-items: center; height: 100vh; }
  #wrap { position: relative; display: inline-block; }
  canvas { display: block; cursor: crosshair; }
  #status {
    position: absolute; bottom: 8px; left: 8px;
    color: #0f0; font: 14px monospace; background: rgba(0,0,0,0.6); padding: 4px 8px; border-radius: 4px;
  }
</style>
</head>
<body>
<div id="wrap">
  <canvas id="c"></canvas>
  <div id="status">Waiting for frame...</div>
</div>
<script>
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const status = document.getElementById('status');

let imgW = 0, imgH = 0;
let dragging = false;
let startX = 0, startY = 0;
let curX = 0, curY = 0;
let lastFrame = null;

function loadFrame() {
  const img = new Image();
  img.onload = function() {
    imgW = img.naturalWidth;
    imgH = img.naturalHeight;
    canvas.width = imgW;
    canvas.height = imgH;
    lastFrame = img;
    redraw();
    status.textContent = imgW + 'x' + imgH;
  };
  img.onerror = function() {};
  img.src = '/frame?' + Date.now();
}

function redraw() {
  if (!lastFrame) return;
  ctx.drawImage(lastFrame, 0, 0);
  if (dragging) {
    const dx = curX - startX;
    const dy = curY - startY;
    const dist = Math.sqrt(dx*dx + dy*dy);

    // dot at start
    ctx.beginPath();
    ctx.arc(startX, startY, 6, 0, 2*Math.PI);
    ctx.fillStyle = 'rgba(0,255,80,0.9)';
    ctx.fill();

    if (dist > 5) {
      // arrow line
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.lineTo(curX, curY);
      ctx.strokeStyle = 'rgba(0,255,80,0.9)';
      ctx.lineWidth = 3;
      ctx.stroke();

      // arrowhead
      const angle = Math.atan2(dy, dx);
      const headLen = 16;
      ctx.beginPath();
      ctx.moveTo(curX, curY);
      ctx.lineTo(curX - headLen*Math.cos(angle - 0.4), curY - headLen*Math.sin(angle - 0.4));
      ctx.moveTo(curX, curY);
      ctx.lineTo(curX - headLen*Math.cos(angle + 0.4), curY - headLen*Math.sin(angle + 0.4));
      ctx.stroke();

      // angle label
      const angleDeg = Math.atan2(dx, -dy) * 180 / Math.PI;
      const normAngle = ((angleDeg % 360) + 360) % 360;
      ctx.fillStyle = 'rgba(0,255,80,0.9)';
      ctx.font = '14px monospace';
      ctx.fillText(normAngle.toFixed(0) + '°', startX + 12, startY - 12);
    }
  }
}

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = imgW / rect.width;
  const scaleY = imgH / rect.height;
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return { x: (clientX - rect.left) * scaleX, y: (clientY - rect.top) * scaleY };
}

function onStart(e) {
  e.preventDefault();
  const p = getPos(e);
  startX = p.x; startY = p.y;
  curX = p.x; curY = p.y;
  dragging = true;
  redraw();
}

function onMove(e) {
  if (!dragging) return;
  e.preventDefault();
  const p = getPos(e);
  curX = p.x; curY = p.y;
  redraw();
}

function onEnd(e) {
  if (!dragging) return;
  e.preventDefault();
  dragging = false;
  const dx = curX - startX;
  const dy = curY - startY;
  const dist = Math.sqrt(dx*dx + dy*dy);

  let angleDeg = 0;
  if (dist >= 10) {
    angleDeg = Math.atan2(dx, -dy) * 180 / Math.PI;
    angleDeg = ((angleDeg % 360) + 360) % 360;
  }

  const u = Math.round(startX);
  const v = Math.round(startY);
  status.textContent = 'Sent (' + u + ', ' + v + ') ' + angleDeg.toFixed(0) + '°';

  fetch('/click', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({u: u, v: v, angle_deg: angleDeg})
  });
}

canvas.addEventListener('mousedown', onStart);
canvas.addEventListener('mousemove', onMove);
canvas.addEventListener('mouseup', onEnd);
canvas.addEventListener('touchstart', onStart, {passive: false});
canvas.addEventListener('touchmove', onMove, {passive: false});
canvas.addEventListener('touchend', onEnd, {passive: false});

setInterval(loadFrame, 100);
</script>
</body>
</html>"""


class CameraClickNode(Node):

    def __init__(self, image_topic, command_topic):
        super().__init__("camera_click_server")
        self._lock = threading.Lock()
        self._latest_jpeg = None

        self.create_subscription(Image, image_topic, self._cb_image, qos_profile_sensor_data)
        self._pub_cmd = self.create_publisher(Vector3Stamped, command_topic, 10)
        self.get_logger().info(f"CameraClickServer: image={image_topic}, command={command_topic}")

    def _cb_image(self, msg: Image):
        try:
            rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            _, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._lock:
                self._latest_jpeg = jpeg.tobytes()
        except Exception as e:
            self.get_logger().warn(f"Image decode error: {e}", throttle_duration_sec=5.0)

    def get_jpeg(self):
        with self._lock:
            return self._latest_jpeg

    def publish_command(self, u, v, angle_deg):
        msg = Vector3Stamped()
        msg.header = Header(stamp=self.get_clock().now().to_msg())
        msg.vector.x = float(u)
        msg.vector.y = float(v)
        msg.vector.z = float(angle_deg)
        self._pub_cmd.publish(msg)
        self.get_logger().info(f"Published command: pixel=({u},{v}) angle={angle_deg:.0f}°")


_node = None


class RequestHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            self._serve_html()
        elif self.path.startswith("/frame"):
            self._serve_frame()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/click":
            self._handle_click()
        else:
            self.send_error(404)

    def _serve_html(self):
        body = HTML_PAGE.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_frame(self):
        jpeg = _node.get_jpeg()
        if jpeg is None:
            self.send_error(503, "No frame yet")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(jpeg)

    def _handle_click(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
            u = int(data["u"])
            v = int(data["v"])
            angle_deg = float(data["angle_deg"])
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            self.send_error(400, str(e))
            return
        _node.publish_command(u, v, angle_deg)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')


def main():
    parser = argparse.ArgumentParser(description="Camera click-to-pose web server")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--image-topic", default="/camera/camera/color/image_raw")
    parser.add_argument("--command-topic", default="/pixel_to_pose/command")
    args = parser.parse_args()

    rclpy.init()
    global _node
    _node = CameraClickNode(args.image_topic, args.command_topic)

    spin_thread = threading.Thread(target=rclpy.spin, args=(_node,), daemon=True)
    spin_thread.start()

    server = HTTPServer(("0.0.0.0", args.port), RequestHandler)
    print(f"Camera click server running on http://0.0.0.0:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
