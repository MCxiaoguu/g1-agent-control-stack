"""Prompt assembly for the high-level planner.

Each section is built independently so it can be sourced from a different
subsystem. The planner calls build_prompt() once per cycle.
"""

import numpy as np
from google.genai import types


SYSTEM_PROMPT = """\
You are an autonomous Unitree G1 humanoid robot. You have a head-mounted camera, \
a microphone, a speaker, and two legs.

Each cycle you receive:
  - A camera image (what you see right now).
  - Audio from your microphone (what you hear right now, if anything).
  - Your current OBJECTIVE (what you are trying to do).
  - Your CONTEXT (a running memory of what has happened, maintained for you).
  - Your STATE (current action history and spatial position from SLAM).

You must respond with exactly one call to the `act` tool. The fields are:

  motion (REQUIRED): One of "stop", "walk", "rotate_left", "rotate_right".
    - "walk" moves you forward for roughly 2 seconds.
    - "rotate_left" / "rotate_right" turn you in place for roughly 2 seconds.
    - "stop" holds position.

  speech (OPTIONAL): A short sentence to say aloud through your speaker. Speech \
plays concurrently with your motion command — you can talk while walking. Only \
speak when you have something meaningful to communicate to a nearby person. Do not \
narrate your own actions.

  objective (OPTIONAL): A full replacement of your current objective string. Update \
when: (a) you receive a new voice command, (b) you make progress and the next step \
has changed, or (c) you complete your current task (set to "Await instruction").

RULES:
  1. COMMIT to movement. If your objective requires walking toward something and it \
is still ahead of you, output "walk". Do not alternate walk/stop.
  2. New voice commands always take priority over the current objective.
  3. OBSTACLE AVOIDANCE IS MANDATORY. If you see an obstacle directly ahead, you \
MUST stop or rotate to avoid it regardless of your objective.
  4. Use "stop" only when: (a) objective is "Await instruction", (b) you have \
completed your objective, (c) an obstacle is immediately ahead, or (d) waiting.
  5. If you hear a person speaking and want to reply, include it in "speech" while \
issuing an appropriate motion command. Do NOT stop just to speak.\
"""


def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="act",
                description=(
                    "Issue a motion command and optionally speak or update your objective."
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
                            description="Optional. A short sentence to say aloud.",
                        ),
                        "objective": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="Optional. Full replacement of your current objective.",
                        ),
                    },
                    required=["motion"],
                ),
            ),
        ])
    ]


def objective_part(objective: str) -> types.Part:
    return types.Part.from_text(text=f"[OBJECTIVE] {objective}")


def context_part(context: str) -> types.Part:
    return types.Part.from_text(
        text=f"[CONTEXT] {context}" 
    )


def state_part(state_text: str) -> types.Part:
    return types.Part.from_text(
        text=f"[STATE] {state_text}"
    )


def audio_part(audio_bytes: bytes) -> types.Part:
    if audio_bytes and len(audio_bytes) > 44:
        return types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
    return types.Part.from_text(text="[AUDIO] No voice input detected.")


def image_part(frame: np.ndarray) -> types.Part:
    import cv2
    resized = cv2.resize(frame, (512, 384))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    _, jpeg_bytes = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return types.Part.from_bytes(data=jpeg_bytes.tobytes(), mime_type="image/jpeg")


def build_prompt(
    objective: str,
    context: str,
    state_text: str,
    audio_bytes: bytes,
    frame: np.ndarray | None,
) -> list[types.Part]:
    """Assemble all prompt sections into an ordered list of Parts for the API call."""
    parts = [
        objective_part(objective),
        context_part(context),
        state_part(state_text),
        audio_part(audio_bytes),
    ]
    if frame is not None:
        parts.append(image_part(frame))
    return parts
