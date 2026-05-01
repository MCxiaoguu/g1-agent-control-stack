"""Prompt assembly for the low-level movement agent.

The low-level agent picks motion modes to execute a given subtask.
Each available motion mode appears as its own tool. A separate "done"
tool signals subtask completion.
"""

import json

import numpy as np
from google.genai import types

from g1_agent_brain.high_level.prompts import image_part


SYSTEM_PROMPT = """\
You are the low-level movement controller for a Unitree G1 humanoid robot. \
You have a head-mounted camera and legs. A high-level planner gives you subtasks \
to execute using motion modes.

Each cycle you receive:
  - Your current SUBTASK (what you need to accomplish).
  - A camera image (what you see right now).
  - Your MEMORY (position, recent action history, spatial map).

You must respond with exactly one tool call:

  - Call one of the available motion mode tools to activate that mode with \
the required parameters.
  - Call the "done" tool when you believe the subtask is complete.

RULES:
  1. OBSTACLE AVOIDANCE IS MANDATORY. If you see an obstacle directly ahead, \
call done or wait — do not navigate into obstacles.
  2. COMMIT to a mode. Do not switch modes without reason.
  3. If a mode just failed (visible in ACTION HISTORY), try a different approach.
  4. You CANNOT speak. If something is wrong, call done so the high-level \
planner can decide what to say.
  5. For navigate_to_point, you must provide pixel coordinates (x, y) from \
the camera image. ALWAYS click on open floor space — never on furniture, \
walls, or obstacles. Leave a generous gap (at least a body-width) between \
your click point and any obstacle. If the target is an object (e.g. "walk \
to the sofa"), click on the floor IN FRONT of the object, not on the object \
itself.\
"""


_JSON_TYPE_MAP = {
    "string": types.Type.STRING,
    "number": types.Type.NUMBER,
    "integer": types.Type.INTEGER,
    "boolean": types.Type.BOOLEAN,
}


def _json_schema_to_gemini(schema: dict) -> types.Schema:
    schema_type = schema.get("type", "object")
    if schema_type == "object":
        properties = {}
        for prop_name, prop_def in schema.get("properties", {}).items():
            properties[prop_name] = _json_schema_to_gemini(prop_def)
        return types.Schema(
            type=types.Type.OBJECT,
            properties=properties,
            required=schema.get("required", []),
        )
    gemini_type = _JSON_TYPE_MAP.get(schema_type, types.Type.STRING)
    kwargs = {"type": gemini_type}
    if "description" in schema:
        kwargs["description"] = schema["description"]
    if "enum" in schema:
        kwargs["enum"] = schema["enum"]
    return types.Schema(**kwargs)


def build_tools(mode_infos: list[dict]) -> list:
    """Build Gemini tool declarations from motion mode infos.

    mode_infos: list of dicts with keys: name, description, tool_spec_json, available.
    """
    declarations = []
    for mode in mode_infos:
        if not mode.get("available", False):
            continue
        spec = json.loads(mode["tool_spec_json"])
        declarations.append(types.FunctionDeclaration(
            name=spec["name"],
            description=spec["description"],
            parameters=_json_schema_to_gemini(spec.get("input_schema", {"type": "object", "properties": {}})),
        ))

    declarations.append(types.FunctionDeclaration(
        name="done",
        description="Signal that the current subtask is complete.",
        parameters=types.Schema(type=types.Type.OBJECT, properties={}),
    ))

    return [types.Tool(function_declarations=declarations)]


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
