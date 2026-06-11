"""SLAM detection loop using ROS timer callback.

Continuously calls Gemini Robotics to detect objects in the camera frame,
resolves 2D pixel points to 3D map-frame coords via the pixel_to_pose
ROS service (/pixel_to_pose/project_pixel, g1_agent_msgs/srv/ProjectPixel, has_angle=False),
and upserts results into SlamMemoryStore.

Runs as a ROS timer in a MutuallyExclusiveCallbackGroup so the executor
handles scheduling and pixel_to_pose service calls resolve properly.
"""

import json
import logging
import os
import re
import time

import cv2
import numpy as np
from google import genai
from google.genai import types
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from g1_agent_msgs.srv import ProjectPixel

from g1_agent_brain.high_level.memory import Memory, SlamMemoryStore
from g1_agent_brain.perception.visual_embedder import VisualEmbedder

logger = logging.getLogger(__name__)

_DETECTION_PROMPT = """\
Get all objects visible in this image. For each object, return a point at its center.

Context — current objective: {objective}
Active subtask: {subtask}

Use the context to generate rich, specific labels. For example:
- If the user mentioned "lab room", label the door "lab room door" not just "door"
- If the subtask is "pick up the ball", mark that ball with pin=true

Return format (STRICT JSON array, no code fencing):
[{{"point": [y, x], "label": "<label>", "pin": <true|false>}}]
The "point" value MUST be a two-element array [y, x], normalized to 0-1000.
Every entry MUST include all three keys: "point", "label", "pin".
If no objects are found, return [].
"""


class SlamDetectionLoop:
    """Keeps SlamMemoryStore updated from camera frames via ROS timer.

    Uses a MutuallyExclusiveCallbackGroup so the executor won't re-enter
    _run_cycle while a previous invocation is still running (e.g. blocked
    on a Gemini API call). This also ensures pixel_to_pose service calls
    resolve properly since they run on an executor thread.
    """

    CROP_SIZE = 64

    def __init__(
        self,
        store: SlamMemoryStore,
        memory: Memory,
        node,
        get_camera_frame_fn,
        gemini_api_key: str,
        dinov2_model_path: str = "",
        dinov2_use_cuda: bool = False,
        detection_interval: float = 0.0,
        model: str = "gemini-robotics-er-1.6-preview",
    ):
        self._store = store
        self._memory = memory
        self._node = node
        self._pixel_to_pose_cb_group = MutuallyExclusiveCallbackGroup()
        self._pixel_to_pose_client = node.create_client(
            ProjectPixel, "/pixel_to_pose/project_pixel",
            callback_group=self._pixel_to_pose_cb_group,
        )
        self._get_camera_frame = get_camera_frame_fn
        self._client = genai.Client(api_key=gemini_api_key)
        self._model = model
        self._detection_interval = max(detection_interval, 0.001)

        if dinov2_model_path and os.path.isfile(dinov2_model_path):
            self._embedder = VisualEmbedder(dinov2_model_path, use_cuda=dinov2_use_cuda)
            logger.info("DINOv2 embedder loaded from %s", dinov2_model_path)
        else:
            self._embedder = None
            if dinov2_model_path:
                logger.warning("DINOv2 model not found at %s — running without visual dedup", dinov2_model_path)

        self._cb_group = MutuallyExclusiveCallbackGroup()
        self._timer = None

    def start(self) -> None:
        self._timer = self._node.create_timer(
            self._detection_interval, self._tick,
            callback_group=self._cb_group)
        logger.info("SlamDetectionLoop started (interval=%.3fs)", self._detection_interval)

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            logger.info("SlamDetectionLoop stopped")

    def _tick(self) -> None:
        try:
            self._run_cycle()
        except Exception:
            logger.exception("SlamDetectionLoop cycle failed")

    def _run_cycle(self) -> None:
        frame = self._get_camera_frame()
        if frame is None:
            return

        objective = self._memory.get("objective") or "none"
        active = self._memory.get("active_subtask")
        subtask_text = active.description if active else "none"

        prompt = _DETECTION_PROMPT.format(objective=objective, subtask=subtask_text)

        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (512, 384))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if frame.shape[2] == 3 else resized
        _, jpeg_bytes = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])
        img_w, img_h = 512, 384

        response = self._client.models.generate_content(
            model=self._model,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes.tobytes(), mime_type="image/jpeg"),
                types.Part.from_text(text=prompt),
            ],
            config=types.GenerateContentConfig(
                temperature=1.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )

        detections = self._parse_response(response.text)
        if not detections:
            return

        valid = []
        crops = []
        for det in detections:
            point = det.get("point")
            label = det.get("label", "").strip()
            pin = bool(det.get("pin", False))

            if not label or not point or len(point) < 2:
                continue

            norm_y, norm_x = point[0], point[1]
            px = int(norm_x / 1000 * img_w)
            py = int(norm_y / 1000 * img_h)

            try:
                pose = self._pixel_to_pose(px, py)
            except Exception:
                continue

            valid.append((label, pose, pin))
            if self._embedder is not None:
                crops.append(self._crop_around(resized, px, py))

        embeddings = (
            self._embedder.embed_crops(crops) if self._embedder and crops else [None] * len(valid)
        )

        for (label, pose, pin), emb in zip(valid, embeddings):
            self._store.upsert(
                label=label,
                x=pose["x"],
                y=pose["y"],
                z=pose["z"],
                description=label,
                pin=pin,
                embedding=emb,
            )
            logger.debug("Upserted '%s' pin=%s at (%.2f, %.2f, %.2f)",
                         label, pin, pose["x"], pose["y"], pose["z"])

        self._memory.notify_slam_store_updated()

    def _pixel_to_pose(self, px: int, py: int, timeout: float = 1.0) -> dict:
        req = ProjectPixel.Request()
        req.u = px
        req.v = py
        req.has_angle = False
        future = self._pixel_to_pose_client.call_async(req)
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.005)
        if not future.done() or future.result() is None:
            raise TimeoutError("pixel_to_pose timed out for (%d, %d)" % (px, py))
        resp = future.result()
        if not resp.success:
            raise RuntimeError("pixel_to_pose failed for (%d, %d): %s" % (px, py, resp.message))
        return {
            "x": resp.point.point.x,
            "y": resp.point.point.y,
            "z": resp.point.point.z,
        }

    def _crop_around(self, image: np.ndarray, cx: int, cy: int) -> np.ndarray:
        h, w = image.shape[:2]
        half = self.CROP_SIZE // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)
        return image[y1:y2, x1:x2]

    def _parse_response(self, text: str) -> list[dict]:
        if not text:
            return []
        text = re.sub(r"```[a-z]*\n?", "", text).strip()
        # gemini-robotics-er often deviates from the requested schema toward
        # its native pointing syntax; repair the two common malformations:
        #   {"point": 653, 532, ...}        -> {"point": [653, 532], ...}
        #   {"point": [..], "forklift", ..} -> {"point": [..], "label": "forklift", ..}
        text = re.sub(r'"point"\s*:\s*(\d+)\s*,\s*(\d+)', r'"point": [\1, \2]', text)
        text = re.sub(r'("point"\s*:\s*\[[^\]]*\])\s*,\s*"([^"]+)"\s*,', r'\1, "label": "\2",', text)
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            logger.warning("Failed to parse detection response: %s", text[:200])
        return []
