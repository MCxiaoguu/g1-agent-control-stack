import logging
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from g1_agent_brain.low_level import prompts_low

logger = logging.getLogger(__name__)


class LowLevelAgent:
    """Picks motion modes to execute a subtask from the high-level planner."""

    def __init__(self, gemini_api_key: str, model: str = "gemini-robotics-er-1.6-preview"):
        self._api_key = gemini_api_key
        self._model_name = model
        self._client = None
        self._config = None

    def initialize(self, mode_infos: list[dict] | None = None) -> None:
        self._client = genai.Client(api_key=self._api_key)
        if mode_infos is None:
            mode_infos = []
        self._config = types.GenerateContentConfig(
            system_instruction=prompts_low.SYSTEM_PROMPT,
            tools=prompts_low.build_tools(mode_infos),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        mode_names = [m["name"] for m in mode_infos if m.get("available")]
        logger.info("LowLevelAgent initialized with model %s (modes: %s)",
                     self._model_name, mode_names)

    def get_action(
        self,
        subtask: str,
        frame: np.ndarray | None,
        memory_text: str,
    ) -> dict[str, Any]:
        """Decide next mode given a subtask, camera frame, and memory.

        Returns dict with keys: mode (str), params (dict), done (bool).
        """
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
