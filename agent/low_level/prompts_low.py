"""Prompt assembly for the low-level movement agent.

The low-level agent picks atomic motion commands to execute a given subtask.
It receives the subtask, camera frame, and memory state. No audio — voice
is the high-level planner's concern.
"""

import numpy as np
from google.genai import types

from agent.high_level.prompts import image_part


SYSTEM_PROMPT = """\
You are the low-level movement controller for a Unitree G1 humanoid robot. \
You have a head-mounted camera and legs. A high-level planner gives you subtasks \
to execute using motion commands.

Each cycle you receive:
  - Your current SUBTASK (what you need to accomplish).
  - A camera image (what you see right now).
  - Your MEMORY (position, recent action history, spatial map).

You must respond with exactly one call to the `act` tool:

  motion: A locomotion or gesture command.
    Locomotion:
    - "walk" moves you forward for roughly 2 seconds.
    - "rotate_left" / "rotate_right" turn you in place for roughly 2 seconds.
    - "stop" holds position.
    Gestures (upper body only, takes ~3 seconds):
    - "wave_hand", "shake_hand", "clap", "high five", "hands up",
      "hug", "heart", "reject", "high wave".

  done: Set to true when you believe the subtask is complete (based on what you \
see and the completion hint). Set to false otherwise.

RULES:
  1. OBSTACLE AVOIDANCE IS MANDATORY. If you see an obstacle directly ahead, \
stop or rotate regardless of your subtask.
  2. COMMIT to movement. Do not alternate walk/stop without reason.
  3. Use "stop" only when: (a) subtask is done, (b) an obstacle is ahead, \
or (c) you need to observe before acting.
  4. If an action just failed (visible in ACTION HISTORY), try a different motion.
  5. You CANNOT speak. If something is wrong, set done=true so the high-level \
planner can decide what to say.\
"""


def build_tools() -> list:
    return [
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="act",
                description="Issue a motion command and signal whether the subtask is complete.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "motion": types.Schema(
                            type=types.Type.STRING,
                            enum=[
                                "stop", "walk", "rotate_left", "rotate_right",
                                "wave_hand", "shake_hand", "clap", "high five",
                                "hands up", "hug", "heart", "reject", "high wave",
                            ],
                            description="A motion or gesture command.",
                        ),
                        "done": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="True if the subtask is complete.",
                        ),
                    },
                    required=["motion", "done"],
                ),
            ),
        ])
    ]


def build_prompt(
    subtask: str,
    memory_text: str,
    frame: np.ndarray | None,
) -> list[types.Part]:
    """Assemble prompt parts for the low-level agent."""
    parts = [
        types.Part.from_text(text=f"[CURRENT SUBTASK] {subtask}"),
        types.Part.from_text(text=memory_text),
    ]
    if frame is not None:
        parts.append(image_part(frame))
    return parts
