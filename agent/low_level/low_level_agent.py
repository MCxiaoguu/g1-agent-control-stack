import logging
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from agent.low_level import prompts_low

logger = logging.getLogger(__name__)

_FAIL_SAFE = {"motion": "stop", "done": False}


class LowLevelAgent:
    """Picks atomic motion commands to execute a subtask from the high-level planner."""

    def __init__(self, gemini_api_key: str, model: str = "gemini-2.0-flash"):
        self._api_key = gemini_api_key
        self._model_name = model
        self._client = None
        self._config = None

    def initialize(self) -> None:
        self._client = genai.Client(api_key=self._api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=prompts_low.SYSTEM_PROMPT,
            tools=prompts_low.build_tools(),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
        )
        logger.info("LowLevelAgent initialized with model %s", self._model_name)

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

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[types.Content(role="user", parts=parts)],
                config=self._config,
            )
        except Exception:
            logger.exception("Gemini API call failed")
            return dict(_FAIL_SAFE)

        try:
            for part in response.candidates[0].content.parts:
                if part.function_call and part.function_call.name == "act":
                    args = dict(part.function_call.args)
                    return {
                        "motion": args.get("motion", "stop"),
                        "done": bool(args.get("done", False)),
                    }
            logger.warning("No act() call in response, defaulting to stop")
            return dict(_FAIL_SAFE)
        except Exception:
            logger.exception("Failed to parse Gemini response")
            return dict(_FAIL_SAFE)
