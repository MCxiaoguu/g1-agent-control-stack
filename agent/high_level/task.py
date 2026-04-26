from dataclasses import dataclass, field


@dataclass
class Subtask:
    description: str
    completion_hint: str = ""

@dataclass
class PlanResult:
    subtask: Subtask | None = None
    speech: str | None = None
    objective: str | None = None
