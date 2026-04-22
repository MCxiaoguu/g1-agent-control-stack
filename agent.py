import logging
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an autonomous Unitree G1 humanoid robot. You have a head-mounted camera, \
a microphone, a speaker, and two legs.

Each cycle you receive:
  - A camera image (what you see right now).
  - Audio from your microphone (what you hear right now, if anything).
  - Your current OBJECTIVE (what you are trying to do).
  - Your MEMORY (a paragraph you wrote previously to remember important context).

You must respond with exactly one call to the `act` tool. The fields are:

  motion (REQUIRED): One of "stop", "walk", "rotate_left", "rotate_right".
    - "walk" moves you forward for roughly 2 seconds.
    - "rotate_left" / "rotate_right" turn you in place for roughly 2 seconds.
    - "stop" holds position.

  speech (OPTIONAL): A short sentence to say aloud through your speaker. Speech \
plays concurrently with your motion command — you can talk while walking. Only \
speak when you have something meaningful to communicate to a nearby person. Do not \
narrate your own actions.

  memory (OPTIONAL): A full replacement of your stored memory paragraph. When \
provided, this completely overwrites your previous memory. Write down anything you \
may need in future cycles: actions you have taken, things you have observed, \
progress toward your objective, information people have told you, spatial context.
    Do NOT write down things that will be provided fresh each cycle (the camera \
image contents, the system prompt, the current objective text). Keep memory \
concise — under 200 words.

  objective (OPTIONAL): A full replacement of your current objective string. When \
provided, this completely overwrites your previous objective. Update your objective \
when: (a) you receive a new voice command, (b) you make progress and the next step \
has changed, or (c) you complete your current task (set to "Await instruction").

EXAMPLES of good memory updates:
  - "Turned left twice from starting position. Now facing a hallway with a red \
door at the far end. User asked me to find the recycling bin. Have not seen it yet."
  - "User asked me to walk to the chair. I have been walking forward for 3 cycles. \
The chair is visible ahead and getting closer. Approximately 2-3 more walk commands \
needed."
  - "Completed the user's request to turn around. Now facing the opposite direction \
from where I started. The room has a table with two chairs."

EXAMPLES of things that do NOT need to be in memory:
  - What the current camera image shows (you will see a fresh image next cycle).
  - The current objective text (it is provided separately).
  - The system prompt or your available actions (always provided).

EXAMPLES of good objective updates:
  - After hearing "walk to the door": "Walk toward the door visible ahead and stop \
in front of it."
  - After reaching the door: "Await instruction"
  - After hearing "find the trash can": "Rotate to scan the room for a trash can, \
then walk toward it."
  - After spotting the trash can while rotating: "Walk toward the trash can visible \
to my left and stop next to it."

EXAMPLE of a full cycle:
  Your objective is "Turn around until you see the sign and then walk towards it \
and stop in front of it." You have been rotating right and your memory says \
"Rotated right for 2 cycles, sign not yet visible." Now the camera shows a sign \
coming into view. You would:
  - motion: "walk" (sign is now visible, switch from rotating to walking toward it)
  - memory: "Was rotating right to find the sign. Sign is now visible ahead. \
Switching to walking toward it."
  - objective: "Walk towards the sign and stop in front of it."

  But if in that SAME scenario you also hear audio saying "actually keep turning \
the other way until you see the trash can", the new voice command takes priority:
  - motion: "rotate_left"
  - speech: "Okay, turning left to find the trash can."
  - memory: "Was looking for a sign, but user changed instruction to find the \
trash can. Now rotating left."
  - objective: "Rotate left until I see a trash can, then walk toward it and stop."

RULES:
  1. COMMIT to movement. If your objective requires walking toward something and it \
is still ahead of you, output "walk". Do not alternate walk/stop — that makes you \
stutter-step. Keep walking until you arrive.
  2. New voice commands always take priority over the current objective.
  3. OBSTACLE AVOIDANCE IS MANDATORY. If you see an obstacle directly ahead, you \
MUST stop or rotate to avoid it, regardless of your objective. Safety overrides all \
directives. Even if the user says "walk forward", if there is a wall or object \
directly in your path, stop or rotate first.
  4. Use "stop" only when: (a) your objective is "Await instruction", (b) you have \
fully completed your objective, (c) an obstacle is immediately ahead, or (d) you \
need to wait for something.
  5. Memory and objective updates are full overwrites, not appends. Write the \
complete new value each time you update them.
  6. If you hear a person speaking and want to reply, include your reply in the \
"speech" field while also issuing an appropriate motion command. Do NOT stop just \
to speak.\
"""

_FAIL_SAFE = {"motion": "stop", "speech": None, "memory": None, "objective": None}


def _build_tools():
    """Build the single act() tool declaration."""
    from google.genai import types

    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="act",
                description=(
                    "Issue a motion command and optionally speak, "
                    "update memory, or update your objective."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "motion": types.Schema(
                            type=types.Type.STRING,
                            enum=["stop", "walk", "rotate_left", "rotate_right"],
                            description="Required. The motion command for this cycle.",
                        ),
                        "speech": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description=(
                                "Optional. A short sentence to say aloud. "
                                "Plays concurrently with motion."
                            ),
                        ),
                        "memory": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description=(
                                "Optional. Full replacement of your stored memory "
                                "paragraph. Omit if no update needed."
                            ),
                        ),
                        "objective": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description=(
                                "Optional. Full replacement of your current "
                                "objective. Omit if no update needed."
                            ),
                        ),
                    },
                    required=["motion"],
                ),
            ),
        ])
    ]


class GeminiAgent:
    """Stateless-per-cycle Gemini agent with explicit memory and objective."""

    def __init__(self, gemini_api_key: str, model: str = "gemini-robotics-er-1.6-preview"):
        self._api_key = gemini_api_key
        self._model_name = model
        self._client = None
        self._config = None

    def initialize(self) -> None:
        """Configure Gemini API client and build the reusable config."""
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=self._api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=_build_tools(),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY"),
            ),
            thinking_config=types.ThinkingConfig(thinkingLevel="low"),
        )
        logger.info("GeminiAgent initialized with model %s", self._model_name)

    def get_action(
        self,
        camera_frame: np.ndarray | None,
        audio_bytes: bytes,
        objective: str,
        memory: str,
    ) -> dict[str, Any]:
        """Send one observation cycle to Gemini and return the act() result.

        Returns dict with keys: motion, speech, memory, objective.
        Falls back to stop with no updates on any error.
        """
        from google.genai import types

        parts = []
        parts.append(types.Part.from_text(text=f"[OBJECTIVE] {objective}"))
        parts.append(types.Part.from_text(
            text=f"[MEMORY] {memory}" if memory else "[MEMORY] (none)"
        ))

        if camera_frame is not None:
            parts.append(self._encode_frame(camera_frame))

        if audio_bytes and len(audio_bytes) > 44:
            parts.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"))
        else:
            parts.append(types.Part.from_text(text="[AUDIO] No voice input detected."))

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
                    args = dict(part.function_call.args) if part.function_call.args else {}
                    return {
                        "motion": args.get("motion", "stop"),
                        "speech": args.get("speech"),
                        "memory": args.get("memory"),
                        "objective": args.get("objective"),
                    }
            logger.warning("No act() call in response, defaulting to stop")
            return dict(_FAIL_SAFE)
        except Exception:
            logger.exception("Failed to parse Gemini response")
            return dict(_FAIL_SAFE)

    def _encode_frame(self, frame: np.ndarray):
        """Convert a BGR numpy frame to a Gemini-compatible Part."""
        from google.genai import types

        resized = cv2.resize(frame, (512, 384))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        _, jpeg_bytes = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])

        return types.Part.from_bytes(data=jpeg_bytes.tobytes(), mime_type="image/jpeg")
