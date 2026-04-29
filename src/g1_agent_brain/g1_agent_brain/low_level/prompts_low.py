"""Prompt assembly for the low-level movement agent.

The low-level agent picks atomic motion commands to execute a given subtask.
It receives the subtask, camera frame, and memory state. No audio — voice
is the high-level planner's concern.
"""

import numpy as np
from google.genai import types

from g1_agent_brain.high_level.prompts import image_part


SYSTEM_PROMPT = """\
You are the low-level movement controller for a Unitree G1 humanoid robot. \
You have a head-mounted camera and legs. A high-level planner gives you subtasks \
to execute using motion commands.

Each cycle you receive:
  - Your current SUBTASK (what you need to accomplish).
  - A camera image (what you see right now).
  - Your MEMORY (position, recent action history, spatial map).

You must respond with exactly one call to the `act` tool:

  motion: A locomotion or gesture command from the available actions.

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


def build_tools(available_actions: list[tuple[str, str]]) -> list:
    """Build Gemini tool declarations from discovered backend actions.

    available_actions: list of (action_name, action_description) tuples
        collected from backend ~/describe services.
    """
    action_names = [name for name, _ in available_actions]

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
                            enum=action_names,
                            description="A motion command. Available: " + ", ".join(
                                f'"{n}" ({d})' for n, d in available_actions
                            ),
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
    parts = [
        types.Part.from_text(text=f"[CURRENT SUBTASK] {subtask}"),
        types.Part.from_text(text=memory_text),
    ]
    if frame is not None:
        parts.append(image_part(frame))
    return parts
