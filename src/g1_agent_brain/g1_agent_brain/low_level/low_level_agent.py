import json
import logging
import time
from typing import Any

import numpy as np
from google import genai
from google.genai import types
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from g1_agent_msgs.msg import MotionModeList, MotionModeStatus
from g1_agent_msgs.srv import ActivateMode

from g1_agent_brain.high_level.memory import Memory
from g1_agent_brain.dashboard_server import DashboardServer
from g1_agent_brain.low_level import prompts_low

logger = logging.getLogger(__name__)


class LowLevelAgent:
    """Picks motion modes to execute a subtask, owns the full motion pipeline.

    Creates its own ROS service client for activate_mode, subscribes to
    available motion modes, and rebuilds Gemini tool config on each update.
    """

    def __init__(
        self,
        gemini_api_key: str,
        model: str,
        node,
        memory: Memory,
        get_camera_frame_fn,
        dashboard: DashboardServer,
    ):
        self._api_key = gemini_api_key
        self._model_name = model
        self._memory = memory
        self._get_camera_frame = get_camera_frame_fn
        self._dashboard = dashboard

        self._client = genai.Client(api_key=gemini_api_key)
        self._config = None

        self._activate_cb_group = MutuallyExclusiveCallbackGroup()
        self._activate_client = node.create_client(
            ActivateMode, "/motion_mode_manager/activate_mode",
            callback_group=self._activate_cb_group,
        )

        transient_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(
            MotionModeList, "/motion_mode_manager/available_modes",
            self._on_modes_updated, transient_qos,
        )
        node.create_subscription(
            MotionModeStatus, "/motion_mode_manager/status",
            self._on_mode_status, reliable_qos,
        )

        logger.info("LowLevelAgent initialized with model %s", self._model_name)

    def _on_modes_updated(self, msg: MotionModeList) -> None:
        mode_infos = [
            {
                "name": m.name,
                "description": m.description,
                "tool_spec_json": m.tool_spec_json,
                "available": m.available,
            }
            for m in msg.modes
        ]
        self._config = types.GenerateContentConfig(
            system_instruction=prompts_low.SYSTEM_PROMPT,
            tools=prompts_low.build_tools(mode_infos),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        mode_names = [m["name"] for m in mode_infos if m.get("available")]
        logger.info("Motion modes updated, rebuilt tools: %s", mode_names)

    def _on_mode_status(self, msg: MotionModeStatus) -> None:
        pass

    def _activate_mode(self, mode_name: str, parameters: dict | None = None) -> bool:
        if not self._activate_client.service_is_ready():
            logger.warning("activate_mode service not ready")
            return False
        req = ActivateMode.Request()
        req.mode_name = mode_name
        req.parameters_json = json.dumps(parameters or {})
        future = self._activate_client.call_async(req)
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if future.done() and future.result() is not None:
            resp = future.result()
            if not resp.success:
                logger.warning("Failed to activate mode '%s': %s", mode_name, resp.message)
            return resp.success
        logger.warning("activate_mode timed out for '%s'", mode_name)
        return False

    def _get_action(
        self,
        subtask: str,
        frame: np.ndarray | None,
        memory_text: str,
    ) -> dict[str, Any]:
        parts = prompts_low.build_prompt(
            subtask=subtask,
            memory_text=memory_text,
            frame=frame,
        )

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=[types.Content(role="user", parts=parts)],
            config=self._config,
        )

        for part in response.candidates[0].content.parts:
            if part.function_call:
                fn_name = part.function_call.name
                args = dict(part.function_call.args) if part.function_call.args else {}

                if fn_name == "done":
                    return {"mode": "no_op", "params": {}, "done": True}

                return {"mode": fn_name, "params": args, "done": False}

        raise ValueError("No tool call in Gemini response")

    def run_action_cycle(self) -> str | None:
        """Full end-to-end low-level tick.

        Returns the active motion name, "done" if subtask completed,
        or None if idle (no active subtask or no modes available).
        """
        subtask = self._memory.get("active_subtask")
        if subtask is None:
            return None

        if self._config is None:
            return None

        frame = self._get_camera_frame()
        memory_text = self._memory.to_prompt_text()

        result = self._get_action(
            subtask=subtask.description,
            frame=frame,
            memory_text=memory_text,
        )

        current = self._memory.get("active_subtask")
        if current is None or current is not subtask:
            return None

        if result.get("done"):
            self._dashboard.clear_nav_overlay()
            self._activate_mode("no_op")
            self._memory.update("action", ("done", "success"))
            self._memory.update("subtask_finish", "done")
            self._memory.update("status", "idle")
            self._push_dashboard(motion="done")
            return "done"

        mode = result["mode"]
        params = result.get("params", {})

        if mode == "navigate_to_point" and frame is not None:
            self._draw_nav_point(frame, params)

        self._activate_mode(mode, params)
        self._push_dashboard(motion=mode)
        self._memory.update("action", (mode, "success"))
        return mode

    def stop(self) -> None:
        self._activate_mode("no_op")

    def _draw_nav_point(self, frame: np.ndarray, params: dict) -> None:
        raw_x = int(params.get("x", 0))
        raw_y = int(params.get("y", 0))
        h, w = frame.shape[:2]
        px = int(raw_x / 1000 * w)
        py = int(raw_y / 1000 * h)
        self._dashboard.set_nav_overlay(px, py, f"nav ({raw_x},{raw_y})")
        logger.info("Nav point: raw=(%d,%d) pixel=(%d,%d)", raw_x, raw_y, px, py)

    def _push_dashboard(self, motion: str) -> None:
        self._dashboard.update_state(
            motion=motion,
            objective=self._memory.get("objective"),
            memory=self._memory.get("context"),
        )
