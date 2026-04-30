"""Async SLAM detection loop.

Continuously calls Gemini Robotics to detect objects in the camera frame,
resolves 2D pixel points to 3D map-frame coords via the pixel_to_pose
ROS service (/pixel_to_pose/project_pixel, g1_agent_msgs/srv/ProjectPixel, has_angle=False),
and upserts results into SlamMemoryStore.

API reference: https://ai.google.dev/gemini-api/docs/robotics-overview
Pointing to objects: https://ai.google.dev/gemini-api/docs/robotics-overview#pointing-to-objects
Coordinate system: points are [y, x] normalized to [0, 1000].
  pixel_x = int(norm_x / 1000 * image_width)
  pixel_y = int(norm_y / 1000 * image_height)
Model: gemini-robotics-er-1.6-preview
Config: temperature=1.0, thinking_budget=0 for detection tasks.
"""

import json
import logging
import re
import threading
import time

import cv2
import numpy as np
from google import genai
from google.genai import types

from g1_agent_brain.high_level.memory import Memory, SlamMemoryStore
from g1_agent_brain.perception.visual_embedder import VisualEmbedder

logger = logging.getLogger(__name__)

_DETECTION_PROMPT = """\
Get all objects visible in this image. For each object, return a point at its center.

Context — current objective: {objective}
Active subtask: {subtask}

Already known objects:
{known_objects}
If you see an object that matches one already known, reuse its EXACT label.
Only create a new label when the object is genuinely new.

Use the context to generate rich, specific labels. For example:
- If the user mentioned "lab room", label the door "lab room door" not just "door"
- If the subtask is "pick up the ball", mark that ball with pin=true

Return format (JSON array, no code fencing):
[{{"point": [y, x], "label": "<label>", "pin": <true|false>}}]
Points are in [y, x] format normalized to 0-1000.
If no objects are found, return [].
"""


class SlamDetectionLoop:
    """Async thread that keeps SlamMemoryStore updated from camera frames.

    Timing: detection_interval is a floor. If the LLM call takes longer,
    the next cycle starts immediately. Set detection_interval=0.0 (default)
    for back-to-back calls with no artificial delay.
    """

    CROP_SIZE = 64

    def __init__(
        self,
        store: SlamMemoryStore,
        memory: Memory,
        pixel_to_pose_fn,
        get_camera_frame_fn,
        gemini_api_key: str,
        embedder: VisualEmbedder | None = None,
        detection_interval: float = 0.0,
        model: str = "gemini-robotics-er-1.6-preview",
    ):
        self._store = store
        self._memory = memory
        self._pixel_to_pose = pixel_to_pose_fn
        self._get_camera_frame = get_camera_frame_fn
        self._client = genai.Client(api_key=gemini_api_key)
        self._embedder = embedder
        self._model = model
        self._detection_interval = detection_interval
        self._shutdown = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._shutdown.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="slam-detection"
        )
        self._thread.start()
        logger.info("SlamDetectionLoop started (interval=%.1fs)", self._detection_interval)

    def stop(self) -> None:
        self._shutdown.set()

    def _loop(self) -> None:
        while not self._shutdown.is_set():
            t_start = time.monotonic()
            try:
                self._run_cycle()
            except Exception:
                logger.exception("SlamDetectionLoop cycle failed")
            elapsed = time.monotonic() - t_start
            sleep_for = max(0.0, self._detection_interval - elapsed)
            if sleep_for > 0:
                self._shutdown.wait(timeout=sleep_for)

    def _run_cycle(self) -> None:
        frame = self._get_camera_frame()
        if frame is None:
            return

        objective = self._memory.get("objective") or "none"
        active = self._memory.get("active_subtask")
        subtask_text = active.description if active else "none"

        known = self._store.get_known_objects_for_prompt()
        if known:
            known_text = json.dumps(known)
        else:
            known_text = "(none yet)"

        prompt = _DETECTION_PROMPT.format(
            objective=objective, subtask=subtask_text, known_objects=known_text,
        )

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

    def _crop_around(self, image: np.ndarray, cx: int, cy: int) -> np.ndarray:
        """Extract a square crop centered at (cx, cy), clamped to image bounds."""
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
        # Strip markdown code fencing if model ignores the instruction
        text = re.sub(r"```[a-z]*\n?", "", text).strip()
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            logger.warning("Failed to parse detection response: %s", text[:200])
        return []
