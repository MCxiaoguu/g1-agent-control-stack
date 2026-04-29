import logging
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from g1_agent_brain.low_level import prompts_low

logger = logging.getLogger(__name__)


class LowLevelAgent:
    """Picks atomic motion commands to execute a subtask from the high-level planner."""

    def __init__(self, gemini_api_key: str, model: str = "gemini-robotics-er-1.6-preview"):
        self._api_key = gemini_api_key
        self._model_name = model
        self._client = None
        self._config = None

    def initialize(self, available_actions: list[tuple[str, str]] | None = None) -> None:
        self._client = genai.Client(api_key=self._api_key)
        if available_actions is None:
            available_actions = [
                ("stop", "Stop all movement"),
                ("walk", "Walk forward"),
                ("rotate_left", "Rotate left"),
                ("rotate_right", "Rotate right"),
            ]
        self._config = types.GenerateContentConfig(
            system_instruction=prompts_low.SYSTEM_PROMPT,
            tools=prompts_low.build_tools(available_actions),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        logger.info("LowLevelAgent initialized with model %s (actions: %s)",
                     self._model_name, [a[0] for a in available_actions])

    def get_action(
        self,
        subtask: str,
        frame: np.ndarray | None,
        memory_text: str,
    ) -> dict[str, Any]:
        """Decide next motion given a subtask, camera frame, and memory.

        Returns dict with keys: motion (str), done (bool).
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
            if part.function_call and part.function_call.name == "act":
                args = dict(part.function_call.args)
                return {
                    "motion": args["motion"],
                    "done": bool(args["done"]),
                }
        raise ValueError("No act() call in Gemini response")
