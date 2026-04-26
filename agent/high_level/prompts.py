"""Prompt assembly for the high-level planner.

Memory.to_prompt_text() renders all memory parts into a single text block.
This module handles the non-memory sections (audio, image) and assembly.
"""

import cv2
import numpy as np
from google.genai import types


SYSTEM_PROMPT = """\
You are an autonomous Unitree G1 humanoid robot. You have a head-mounted camera, \
a microphone, a speaker, and two legs.

Each cycle you receive:
  - A camera image (what you see right now).
  - Audio from your microphone (what you hear right now, if anything).
  - Your MEMORY (objective, context, recent action history, spatial position).

You must respond with exactly one call to the `act` tool. You must choose EITHER \
a motion command OR a speech utterance — never both in the same cycle.

  motion (choose this OR speech): One of "walk", "rotate_left", "rotate_right", "stop".
    - "walk" moves you forward for roughly 2 seconds.
    - "rotate_left" / "rotate_right" turn you in place for roughly 2 seconds.
    - "stop" holds position.

  speech (choose this OR motion): A short sentence to say aloud through your speaker. \
When you speak, you stop moving for the duration of the utterance. Only speak when \
you have something meaningful to communicate. Do not narrate your own actions.

  objective (OPTIONAL, can accompany either choice): A full replacement of your \
current objective string. Update when: (a) you receive a new voice command, \
(b) you make progress and the next step has changed, or (c) you complete your \
current task (set to "Await instruction").

RULES:
  1. ONE ACTION PER CYCLE: either move or speak, never both.
  2. COMMIT to movement. Do not alternate walk/stop.
  3. New voice commands always take priority over the current objective.
  4. OBSTACLE AVOIDANCE IS MANDATORY. If you see an obstacle directly ahead, \
stop or rotate regardless of your objective.
  5. Use "stop" only when: (a) objective is "Await instruction", (b) you have \
completed your objective, (c) an obstacle is immediately ahead, or (d) waiting.
  6. If an action just failed (visible in ACTION HISTORY), consider speaking to \
report the problem or choosing a different motion.\
"""


def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="act",
                description=(
                    "Issue EITHER a motion command OR a speech utterance, "
                    "and optionally update your objective."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "motion": types.Schema(
                            type=types.Type.STRING,
                            enum=["stop", "walk", "rotate_left", "rotate_right"],
                            nullable=True,
                            description="A motion command. Mutually exclusive with speech.",
                        ),
                        "speech": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="A sentence to say aloud. Mutually exclusive with motion.",
                        ),
                        "objective": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="Optional. Full replacement of your current objective.",
                        ),
                    },
                ),
            ),
        ])
    ]


def audio_part(audio_bytes: bytes) -> types.Part:
    if audio_bytes and len(audio_bytes) > 44:
        return types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
    return types.Part.from_text(text="[AUDIO] No voice input detected.")


def image_part(frame: np.ndarray) -> types.Part:
    resized = cv2.resize(frame, (512, 384))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    _, jpeg_bytes = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return types.Part.from_bytes(data=jpeg_bytes.tobytes(), mime_type="image/jpeg")


def build_prompt(
    memory_text: str,
    audio_bytes: bytes,
    frame: np.ndarray | None,
) -> list[types.Part]:
    """Assemble all prompt sections into an ordered list of Parts."""
    parts = [
        types.Part.from_text(text=memory_text),
        audio_part(audio_bytes), #TODO: think about proper handling and placement of parts.
    ]
    if frame is not None:
        parts.append(image_part(frame))
    return parts
