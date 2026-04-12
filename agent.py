import logging
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an autonomous Unitree G1 humanoid robot. You see through your head camera \
and hear through a microphone.

Every few seconds you receive an observation containing a camera image and any \
voice transcripts from nearby people (with timestamps relative to the last observation).

You must respond with BOTH:
1. A brief text description of what you see (3-5 words, e.g. "hallway with open door").
2. Exactly ONE tool call to decide your next action.

Available actions:
- rotate(direction): Turn left or right to look around.
- walk(): Walk forwards toward something.
- speak(text): Say something to people nearby. Be concise.
- stop(): Stand still and observe.

Guidelines:
- If someone speaks to you, prioritize responding with speak().
- Stand still and wait for direction when idle.
- If you have not been asked to do anything, ALWAYS use the stop() command. If you were asked to do something, and have completed it, ALWAYS use the stop() command. Only take movement actions when you have been asked to do something and have NOT yet completed it.
- Be safe — stop if unsure.
- Keep spoken responses short (one sentence).\
"""


def _build_tools():
    """Build tool declarations using the google.genai types."""
    from google.genai import types

    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="rotate",
                description="Rotate the robot in place. Use this to look around or face a different direction.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "direction": types.Schema(
                            type=types.Type.STRING,
                            enum=["left", "right"],
                            description="Direction to rotate.",
                        ),
                    },
                    required=["direction"],
                ),
            ),
            types.FunctionDeclaration(
                name="walk",
                description="Walk the robot forward. Use this to move towards something or explore.",
            ),
            types.FunctionDeclaration(
                name="speak",
                description="Say something through the robot's speaker. Use this to respond to people nearby.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "text": types.Schema(
                            type=types.Type.STRING,
                            description="The text to speak aloud.",
                        ),
                    },
                    required=["text"],
                ),
            ),
            types.FunctionDeclaration(
                name="stop",
                description="Stop all movement and stand still.",
            ),
        ])
    ]


class GeminiAgent:
    """Manages an ongoing Gemini conversation with vision and function calling."""

    def __init__(self, gemini_api_key: str, model: str = "gemini-3.1-flash-lite-preview"):
        self._api_key = gemini_api_key
        self._model_name = model
        self._client = None
        self._chat = None

    def initialize(self) -> None:
        """Configure Gemini API and start a chat session."""
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=self._api_key)
        tools = _build_tools()

        self._chat = self._client.chats.create(
            model=self._model_name,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=tools,
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="AUTO"),
                ),
            ),
        )
        logger.info("GeminiAgent initialized with model %s", self._model_name)

    def get_action(
        self,
        camera_frame: np.ndarray | None,
        transcript: list[tuple[float, str]],
    ) -> tuple[str, dict[str, Any], str]:
        """Send an observation to Gemini and return (tool_name, tool_args, scene_description).

        Returns ("stop", {}, "") on any API error for fail-safe behavior.
        """
        from google.genai import types

        parts = []

        # Camera image
        if camera_frame is not None:
            parts.append(self._encode_frame(camera_frame))

        # Transcript text
        parts.append(types.Part.from_text(text=self._format_transcript(transcript)))

        try:
            response = self._chat.send_message(parts)
        except Exception:
            logger.exception("Gemini API call failed")
            return ("stop", {}, "")

        # Parse text description and function call from response
        try:
            scene = ""
            tool_name = None
            tool_args = {}
            for part in response.candidates[0].content.parts:
                if part.text:
                    scene = part.text.strip()
                if part.function_call:
                    fc = part.function_call
                    tool_name = fc.name
                    tool_args = dict(fc.args) if fc.args else {}
            if tool_name:
                return (tool_name, tool_args, scene)
            logger.warning("Gemini returned no function call, defaulting to stop")
            return ("stop", {}, scene)
        except Exception:
            logger.exception("Failed to parse Gemini response")
            return ("stop", {}, "")

    def _encode_frame(self, frame: np.ndarray):
        """Convert a BGR numpy frame to a Gemini-compatible Part."""
        from google.genai import types

        resized = cv2.resize(frame, (512, 384))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        _, jpeg_bytes = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])

        return types.Part.from_bytes(data=jpeg_bytes.tobytes(), mime_type="image/jpeg")

    def _format_transcript(self, transcript: list[tuple[float, str]]) -> str:
        """Format transcript entries as timestamped text."""
        if not transcript:
            return "[Observation] No voice input detected."

        lines = ["[Observation] Voice input:"]
        for rel_time, text in transcript:
            lines.append(f"  [{rel_time:.1f}s] {text}")
        return "\n".join(lines)
