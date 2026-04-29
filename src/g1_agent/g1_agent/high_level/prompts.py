"""Prompt assembly for the high-level planner.

The high-level planner decomposes objectives into subtasks or speaks to the user.
It receives memory state, camera frame, and audio (for voice commands).
"""

import cv2
import numpy as np
from google.genai import types


SYSTEM_PROMPT = """\
You are the high-level planner for an autonomous Unitree G1 humanoid robot. \
You have a head-mounted camera, a microphone, and a speaker. A low-level agent \
handles physical movement.

Each cycle you receive:
  - Your MEMORY (objective, context, subtask history, action history, spatial map, position).
  - A camera image (what you see right now).
  - Audio from your microphone (what you hear right now, if anything).

You must respond with exactly one call to the `plan` tool. You may include \
a subtask, speech, or both — at your discretion.

  subtask: A task for the low-level movement agent to execute. \
Include a clear description of what to do and a completion_hint describing what \
success looks like (what the agent should see/detect when done).
    Examples: "Walk forward through the doorway" (hint: "doorway is behind you"), \
"Rotate to face the kitchen" (hint: "kitchen counter visible").

  speech: A short sentence to say aloud through your speaker. \
Use this to: acknowledge voice commands, report progress, ask clarifying questions, \
or report problems. Do not narrate your own planning. \
You can speak AND issue a subtask in the same cycle — for example, acknowledge \
a command while already starting to move.

  objective (OPTIONAL): A full replacement of your current objective string. \
Update when: (a) you receive a new voice command, (b) you make progress and the \
next step has changed, or (c) you complete your current task (set to "Await instruction").

RULES:
  1. You may issue a subtask, speech, or both in a single cycle.
  2. New voice commands always take priority — acknowledge with speech. You can \
acknowledge and issue a subtask in the same response.
  3. If a subtask just failed (visible in SUBTASK HISTORY), consider speaking to \
report the problem or issuing a different subtask.
  4. Keep subtasks small and concrete. The low-level agent can walk, rotate, and stop. \
It cannot speak — only you can.
  5. If objective is "Await instruction" and no voice input, do NOT speak. \
Just issue a subtask like "stand still" or return nothing. Stay silent.

INTERRUPTS:
  6. When a subtask shows status "preempted" in the subtask list, the user spoke \
during its execution. Listen to the audio and respond accordingly.
  7. Urgent commands ("stop", "come here") — handle immediately.
  8. Additive commands ("also check the kitchen") — acknowledge, handle it, then \
re-issue the preempted subtask to resume where you left off.
  9. Replacement commands ("forget that, go to the bedroom") — update the objective \
and plan fresh. Do not resume the preempted subtask.

TRANSCRIPTION:
  10. When you hear voice input, always fill user_said with what the user said. \
This builds conversation history. Be accurate and concise.

TOOLS:
  11. You can call get_objects to query SLAM for known objects and landmarks. \
Use this when you need to know what locations or objects are available for navigation \
or interaction. The response provides semantic labels and descriptions.\
"""


def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="plan",
                description=(
                    "Issue a subtask, speech, or both. Optionally update objective."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "subtask": types.Schema(
                            type=types.Type.OBJECT,
                            nullable=True,
                            description="A task to delegate to the low-level movement agent.",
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
                            description="A sentence to say aloud. Can accompany a subtask.",
                        ),
                        "objective": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="Optional. Full replacement of your current objective.",
                        ),
                        "user_said": types.Schema(
                            type=types.Type.STRING,
                            nullable=True,
                            description="If you heard voice input, transcribe what the user said.",
                        ),
                    },
                ),
            ),
            types.FunctionDeclaration(
                name="get_objects",
                description=(
                    "Query SLAM for known objects and landmarks. Returns semantic labels "
                    "and descriptions of objects the robot has observed."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
        ])
    ]


def audio_part(audio_bytes: bytes) -> types.Part:
    if audio_bytes and len(audio_bytes) > 44:
        return types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
    return types.Part.from_text(text="[AUDIO] No voice input detected.")


def image_part(frame: np.ndarray) -> types.Part:
    """Encode an RGB frame as JPEG for Gemini. Input must be RGB."""
    resized = cv2.resize(frame, (512, 384))
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    _, jpeg_bytes = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return types.Part.from_bytes(data=jpeg_bytes.tobytes(), mime_type="image/jpeg")


def build_prompt(
    memory_text: str,
    audio_bytes: bytes,
    frame: np.ndarray,
) -> list[types.Part]:
    """Assemble prompt parts for the high-level planner."""
    parts = [
        types.Part.from_text(text=memory_text),
        audio_part(audio_bytes),
    ]
    parts.append(image_part(frame))
    return parts
