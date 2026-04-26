"""Prompt assembly for the high-level planner.

The high-level planner decomposes objectives into subtasks or speaks to the user.
It receives memory state + audio (for voice commands) but no camera frame —
visual perception is the low-level agent's job.
"""

import cv2
import numpy as np
from google.genai import types


SYSTEM_PROMPT = """\
You are the high-level planner for an autonomous Unitree G1 humanoid robot. \
You have a microphone and a speaker. A low-level agent handles physical movement \
using a head-mounted camera.

Each cycle you receive:
  - Your MEMORY (objective, context, subtask history, action history, spatial map, position).
  - Audio from your microphone (what you hear right now, if anything).

You must respond with exactly one call to the `plan` tool. You must choose EITHER \
a subtask to delegate to the low-level agent OR a speech utterance — never both.

  subtask (choose this OR speech): A task for the low-level movement agent to execute. \
Include a clear description of what to do and a completion_hint describing what \
success looks like (what the agent should see/detect when done).
    Examples: "Walk forward through the doorway" (hint: "doorway is behind you"), \
"Rotate to face the kitchen" (hint: "kitchen counter visible").

  speech (choose this OR subtask): A short sentence to say aloud through your speaker. \
Use this to: acknowledge voice commands, report progress, ask clarifying questions, \
or report problems. Do not narrate your own planning.

  objective (OPTIONAL, can accompany either choice): A full replacement of your \
current objective string. Update when: (a) you receive a new voice command, \
(b) you make progress and the next step has changed, or (c) you complete your \
current task (set to "Await instruction").

RULES:
  1. ONE OUTPUT PER CYCLE: either delegate a subtask or speak, never both.
  2. New voice commands always take priority — acknowledge with speech first, then \
subtask on the next cycle.
  3. If a subtask just failed (visible in SUBTASK HISTORY), consider speaking to \
report the problem or issuing a different subtask.
  4. Keep subtasks small and concrete. The low-level agent can walk, rotate, and stop. \
It cannot speak — only you can.
  5. If objective is "Await instruction" and no voice input, choose speech: \
"Waiting for instructions" or stay quiet with a no-op subtask like "stand still".\
"""


def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="plan",
                description=(
                    "Issue EITHER a subtask for the low-level agent OR a speech utterance, "
                    "and optionally update your objective."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "subtask": types.Schema(
                            type=types.Type.OBJECT,
                            nullable=True,
                            description="A task to delegate. Mutually exclusive with speech.",
                            properties={
                                "description": types.Schema(
                                    type=types.Type.STRING,
                                    description="What the low-level agent should do.",
                                ),
                                "completion_hint": types.Schema(
                                    type=types.Type.STRING,
                                    description="How to know the subtask is done.",
                                ),
                            },
                        ),
                        "speech": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="A sentence to say aloud. Mutually exclusive with subtask.",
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
) -> list[types.Part]:
    """Assemble prompt parts for the high-level planner (no camera frame)."""
    return [
        types.Part.from_text(text=memory_text),
        audio_part(audio_bytes),
    ]
