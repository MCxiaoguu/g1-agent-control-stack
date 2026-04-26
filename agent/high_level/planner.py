import logging
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from agent.high_level.prompts import SYSTEM_PROMPT, build_prompt, build_tools
from agent.high_level.task import PlanResult, Subtask

logger = logging.getLogger(__name__)

_FAIL_SAFE = PlanResult(speech="Something went wrong, I'll wait for instructions.")


class HighLevelPlanner:
    """Decomposes objectives into subtasks or speaks to the user.

    Maintains multi-turn conversation history as real Content objects
    so the Gemini KV cache can keep the stable prefix warm.
    Conversation first, memory last — old turns never change.
    """

    def __init__(self, gemini_api_key: str, model: str = "gemini-2.0-flash"):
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
    ) -> PlanResult:
        """Decide next subtask or speech given memory + audio + conversation history.

        conversation: list of {"role": "user"|"model", "text": str} from Memory.
        These are passed as real Content objects before the current memory+audio
        so the KV cache keeps the growing conversation prefix warm.
        """
        history = [
            types.Content(
                role=turn["role"],
                parts=[types.Part.from_text(text=turn["text"])],
            )
            for turn in conversation
        ]

        current_parts = build_prompt(memory_text=memory_text, audio_bytes=audio_bytes)
        current = types.Content(role="user", parts=current_parts)

        contents = history + [current]

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=contents,
                config=self._config,
            )
        except Exception:
            logger.exception("Gemini API call failed")
            return PlanResult(speech=_FAIL_SAFE.speech)

        return self._parse_response(response)

    def _parse_response(self, response) -> PlanResult:
        try:
            for part in response.candidates[0].content.parts:
                if part.function_call and part.function_call.name == "plan":
                    args = dict(part.function_call.args)
                    subtask = None
                    if args.get("subtask"):
                        st = args["subtask"]
                        subtask = Subtask(
                            description=st.get("description", ""),
                            completion_hint=st.get("completion_hint", ""),
                        )
                    return PlanResult(
                        subtask=subtask,
                        speech=args.get("speech"),
                        objective=args.get("objective"),
                    )
            logger.warning("No plan() call in response, falling back")
            return PlanResult(speech=_FAIL_SAFE.speech)
        except Exception:
            logger.exception("Failed to parse Gemini response")
            return PlanResult(speech=_FAIL_SAFE.speech)
