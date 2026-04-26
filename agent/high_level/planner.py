import logging
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from agent.high_level.prompts import SYSTEM_PROMPT, build_prompt, build_tools

logger = logging.getLogger(__name__)

_FAIL_SAFE = {"motion": "stop", "speech": None, "objective": None}


class GeminiAgent:
    """High-level loop: decide next action given observations + memory."""

    def __init__(self, gemini_api_key: str, model: str = "gemini-robotics-er-1.6-preview"):
        self._api_key = gemini_api_key
        self._model_name = model
        self._client = None
        self._config = None

    def initialize(self) -> None:
        self._client = genai.Client(api_key=self._api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=build_tools(), #TODO: add a get_route() tool that calls the route planner microservice
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
            thinking_config=types.ThinkingConfig(thinkingLevel="low"),
        )
        logger.info("GeminiAgent initialized with model %s", self._model_name)

    def get_action(
        self,
        frame: np.ndarray | None,
        audio_bytes: bytes,
        memory_text: str,
    ) -> dict[str, Any]:
        """Assemble prompt and return act() result.

        memory_text is the pre-rendered text from Memory.to_prompt_text(),
        which includes objective, context, action history, and SLAM.

        Returns dict with keys: motion, speech, objective.
        """
        parts = build_prompt(
            memory_text=memory_text,
            audio_bytes=audio_bytes,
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
                        "motion": args.get("motion"),
                        "speech": args.get("speech"),
                        "objective": args.get("objective"),
                    }
            logger.warning("No act() call in response, defaulting to stop")
            return dict(_FAIL_SAFE)
        except Exception:
            logger.exception("Failed to parse Gemini response")
            return dict(_FAIL_SAFE)
