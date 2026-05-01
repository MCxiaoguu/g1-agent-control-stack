import logging
import threading
from typing import Any, Callable

import numpy as np
from google import genai
from google.genai import types

from g1_agent_brain.high_level.bridge import BridgeClient
from g1_agent_brain.high_level.memory import Memory
from g1_agent_brain.high_level.prompts import SYSTEM_PROMPT, build_prompt, build_tools
from g1_agent_brain.high_level.task import PlanResult, Subtask
from g1_agent_brain.dashboard_server import DashboardServer

logger = logging.getLogger(__name__)

_MAX_QUERY_TURNS = 5


class HighLevelPlanner:
    """Decomposes objectives into subtasks or speaks to the user.

    Owns the full planning pipeline: multi-turn Gemini loop, query_object
    resolution, memory updates, TTS, and dashboard pushes.

    Maintains multi-turn conversation history as real Content objects
    so the Gemini KV cache can keep the stable prefix warm.
    """

    def __init__(
        self,
        gemini_api_key: str,
        model: str,
        memory: Memory,
        listener,
        bridge_host: str,
        bridge_port: int,
        dashboard: DashboardServer,
        get_camera_frame_fn: Callable,
    ):
        self._api_key = gemini_api_key
        self._model_name = model
        self._memory = memory
        self._listener = listener
        self._bridge = BridgeClient(bridge_host, bridge_port)
        self._dashboard = dashboard
        self._get_camera_frame = get_camera_frame_fn
        self._client = None
        self._config = None

    def initialize(self) -> None:
        self._client = genai.Client(api_key=self._api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=build_tools(),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        try:
            self._bridge.connect()
            self._bridge.call({"cmd": "ping"})
            logger.info("Bridge connected")
        except ConnectionRefusedError:
            logger.error("Bridge not running — start lerobot_bridge.py first")
        logger.info("HighLevelPlanner initialized with model %s", self._model_name)

    def run_planning_cycle(
        self,
        audio_bytes: bytes = b"",
        cancel_check: Callable[[], bool] | None = None,
    ) -> PlanResult | None:
        """Full end-to-end planning action.

        Reads memory and camera, runs multi-turn query_object resolution,
        applies result to memory, triggers TTS, and pushes dashboard.

        cancel_check: callable returning True if this cycle should abort
        (e.g. threading.Event.is_set). Checked before each Gemini call.
        Returns None if cancelled.
        """
        memory_text = self._memory.to_prompt_text()
        conversation = self._memory.get("conversation")
        frame = self._get_camera_frame()

        has_audio = audio_bytes is not None and len(audio_bytes) > 44
        has_frame = frame is not None
        logger.info("[PLANNER] called  audio=%s  frame=%s  conv=%d",
                    has_audio, has_frame, len(conversation))

        result = self._run_planner_turns(
            memory_text=memory_text,
            audio_bytes=audio_bytes,
            conversation=conversation,
            frame=frame,
            cancel_check=cancel_check,
        )

        if result is None:
            return None

        if cancel_check is not None and cancel_check():
            return None

        self._apply_plan_result(result)
        return result

    def _run_planner_turns(
        self,
        memory_text: str,
        audio_bytes: bytes,
        conversation: list[dict],
        frame,
        cancel_check: Callable[[], bool] | None,
    ) -> PlanResult | None:
        extra_contents: list[types.Content] = []

        for turn in range(_MAX_QUERY_TURNS):
            if cancel_check is not None and cancel_check():
                logger.info("[PLANNER] cancelled at turn %d", turn)
                return None

            fn_name, args = self._call_gemini(
                memory_text=memory_text,
                audio_bytes=audio_bytes,
                conversation=conversation,
                frame=frame,
                extra_contents=extra_contents if extra_contents else None,
            )

            if fn_name == "query_object":
                label = args.get("label", "")
                get_pose = bool(args.get("get_pose", False))
                result = self._resolve_query_object(label, get_pose)
                logger.info("[PLANNER] query_object('%s', get_pose=%s) → %s",
                            label, get_pose, result)

                extra_contents.append(types.Content(
                    role="model",
                    parts=[types.Part(function_call=types.FunctionCall(
                        name="query_object", args=args
                    ))],
                ))
                extra_contents.append(types.Content(
                    role="user",
                    parts=[types.Part(function_response=types.FunctionResponse(
                        name="query_object",
                        response={"result": result},
                    ))],
                ))
                continue

            if fn_name == "plan":
                subtask = None
                if args.get("subtask"):
                    st = args["subtask"]
                    subtask = Subtask(
                        description=st.get("description", ""),
                        completion_hint=st.get("completion_hint", ""),
                    )
                result = PlanResult(
                    subtask=subtask,
                    speech=args.get("speech"),
                    objective=args.get("objective"),
                    user_said=args.get("user_said"),
                )
                logger.info("[PLANNER] result  subtask=%s  speech=%s  user_said=%s",
                            result.subtask.description if result.subtask else None,
                            repr(result.speech[:60]) if result.speech else None,
                            repr(result.user_said[:60]) if result.user_said else None)
                return result

            logger.warning("[PLANNER] unexpected function call: %s", fn_name)
            break

        raise ValueError(f"Planner did not call plan() within {_MAX_QUERY_TURNS} turns")

    def _call_gemini(
        self,
        memory_text: str,
        audio_bytes: bytes,
        conversation: list[dict],
        frame: np.ndarray | None = None,
        extra_contents: list[types.Content] | None = None,
    ) -> tuple[str, Any]:
        """Single Gemini call within the multi-turn loop.

        Returns (function_name, args_dict).
        """
        history = [
            types.Content(
                role=turn["role"],
                parts=[types.Part.from_text(text=turn["text"])],
            )
            for turn in conversation
        ]

        current_parts = build_prompt(memory_text=memory_text, audio_bytes=audio_bytes, frame=frame)
        current = types.Content(role="user", parts=current_parts)

        contents = history + [current]
        if extra_contents:
            contents = contents + extra_contents

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=contents,
            config=self._config,
        )

        return self._parse_response(response)

    def _parse_response(self, response) -> tuple[str, Any]:
        for part in response.candidates[0].content.parts:
            if part.function_call:
                return part.function_call.name, dict(part.function_call.args)
        raise ValueError("No function call in Gemini response")

    def _resolve_query_object(self, label: str, get_pose: bool) -> dict | None:
        if self._memory.slam_store is None:
            return None
        return self._memory.slam_store.query(label, get_pose=get_pose)

    def _apply_plan_result(self, result: PlanResult) -> None:
        self._memory.apply_plan_result(result)

        has_speech = result.speech and result.speech.strip()
        has_subtask = result.subtask is not None

        if has_speech:
            if has_subtask:
                threading.Thread(target=self._speak, args=(result.speech,), daemon=True, name="tts").start()
            else:
                self._speak(result.speech)

        self._push_dashboard(
            motion="stop",
            speech=result.speech if has_speech else None,
        )

    def _speak(self, text: str) -> float:
        try:
            resp = self._bridge.call({"cmd": "speak", "text": text})
            return resp.get("duration", 0.0)
        except Exception:
            logger.warning("Bridge speak failed", exc_info=True)
            return 0.0

    def _push_dashboard(self, motion: str, speech: str | None) -> None:
        self._dashboard.update_state(
            motion=motion,
            objective=self._memory.get("objective"),
            memory=self._memory.get("context"),
            speech=speech,
        )
