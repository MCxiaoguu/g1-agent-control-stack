import logging
import threading
import time
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass
class ActionRecord:
    motion: str
    outcome: Literal["success", "failed", "cancelled"]
    timestamp: float


@dataclass
class SlamSnapshot:  # subject to changes
    x: float
    y: float
    yaw: float
    map_summary: str


class Memory:
    """Unified agent memory composed of named parts.

    Parts:
      - objective: current goal string, set by planner
      - context: compacted narrative from memory agent (future)
      - action_history: recent action records, set by loop/executor
      - slam: latest spatial snapshot, set by ros_bridge

    All parts are thread-safe. The planner reads the whole memory
    as prompt text via to_prompt_text().
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._objective: str = "Await instruction"
        self._context: str = ""
        self._action_history: list[ActionRecord] = []
        self._slam: SlamSnapshot | None = None

    def update(self, part: str, data) -> None:
        """Update a named part of memory.

        part: "objective" (str), "context" (str),
              "action" (tuple of motion, outcome), "slam" (SlamSnapshot)
        """
        with self._lock:
            if part == "objective":
                self._objective = str(data)
            elif part == "context":
                self._context = str(data)
            elif part == "action":
                motion, outcome = data
                self._action_history.append(
                    ActionRecord(motion=motion, outcome=outcome, timestamp=time.monotonic())
                )
                if len(self._action_history) > 20:
                    self._action_history = self._action_history[-20:]
            elif part == "slam":
                self._slam = data
            else:
                logger.warning("Unknown memory part: %s", part)

    def get(self, part: str):
        """Read a named part. Returns None for unset parts."""
        with self._lock:
            if part == "objective":
                return self._objective
            elif part == "context":
                return self._context
            elif part == "action_history":
                return list(self._action_history)
            elif part == "slam":
                return self._slam
            else:
                logger.warning("Unknown memory part: %s", part)
                return None

    def to_prompt_text(self) -> str:
        """Render all parts into a single text block for the planner prompt."""
        with self._lock:
            sections = []

            sections.append(f"[OBJECTIVE] {self._objective}")

            if self._context:
                sections.append(f"[CONTEXT] {self._context}")

            if self._action_history:
                recent = self._action_history[-5:]
                lines = [f"  {r.motion} -> {r.outcome}" for r in recent]
                sections.append("[ACTION HISTORY]\n" + "\n".join(lines))

            if self._slam:
                s = self._slam
                sections.append(
                    f"[POSITION] x={s.x:.2f} y={s.y:.2f} yaw={s.yaw:.1f} | {s.map_summary}"
                )

            return "\n".join(sections)

    def clear(self) -> None:
        with self._lock:
            self._objective = "Await instruction"
            self._context = ""
            self._action_history.clear()
            self._slam = None

class MemoryIO:
    #TODO: memory read n write in files or others. be extensible for future use, e.g. human debugging, or sharing between different agents.
    pass

