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
    ) -> PlanResult:
        """Decide next subtask or speech given memory + audio + frame + conversation history.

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

        current_parts = build_prompt(memory_text=memory_text, audio_bytes=audio_bytes, frame=frame)
        current = types.Content(role="user", parts=current_parts)

        contents = history + [current]

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=contents,
            config=self._config,
        )

        return self._parse_response(response)

    def _parse_response(self, response) -> PlanResult:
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
                    user_said=args.get("user_said"),
                )
            if part.function_call and part.function_call.name == "get_objects":
                logger.info("Planner called get_objects (SLAM stub — returning empty)")
                return PlanResult()
        raise ValueError("No plan() call in Gemini response")
