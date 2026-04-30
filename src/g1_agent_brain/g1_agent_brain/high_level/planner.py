import logging
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from g1_agent_brain.high_level.prompts import SYSTEM_PROMPT, build_prompt, build_tools
from g1_agent_brain.high_level.task import PlanResult, Subtask

logger = logging.getLogger(__name__)


class HighLevelPlanner:
    """Decomposes objectives into subtasks or speaks to the user.

    Maintains multi-turn conversation history as real Content objects
    so the Gemini KV cache can keep the stable prefix warm.
    Conversation first, memory last — old turns never change.
    """

    def __init__(self, gemini_api_key: str, model: str):
        self._api_key = gemini_api_key
        self._model_name = model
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
        logger.info("HighLevelPlanner initialized with model %s", self._model_name)

    def get_plan(
        self,
        memory_text: str,
        audio_bytes: bytes,
        conversation: list[dict],
        frame: np.ndarray | None = None,
        extra_contents: list[types.Content] | None = None,
    ) -> tuple[str, Any]:
        """Single Gemini call within a multi-turn loop.

        Returns (function_name, args_dict) so the caller (loop.py) can decide
        whether to resolve a query_object call or accept a plan call.

        extra_contents: injected function_response Content objects from prior
        query_object resolutions in the same planning cycle.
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
