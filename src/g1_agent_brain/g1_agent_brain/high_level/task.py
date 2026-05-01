from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Subtask:
    description: str
    completion_hint: str = ""
    status: Literal["pending", "active", "done", "failed", "timeout", "preempted"] = "pending"


@dataclass
class PlanResult:
    subtask: Subtask | None = None  # TODO: expand to subtasks: list[Subtask] for sequential subtask pool
    speech: str | None = None
    objective: str | None = None
    user_said: str | None = None
