import logging
import threading
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass
class ActionRecord:
    motion: str
    outcome: Literal["success", "failed", "cancelled"]
    timestamp: float


@dataclass
class SlamSnapshot:
    x: float
    y: float
    yaw: float
    map_summary: str


class State:
    """System-managed state updated by the executor and ROS bridge.

    Written by the low-level loop; read by the planner each cycle to
    populate the [STATE] prompt section.
    """

    def __init__(self):
        pass

    def record_action(self, motion: str, outcome: str) -> None:
        """Called by executor when an action completes or fails."""
        pass

    def update_slam(self, x: float, y: float, yaw: float, map_summary: str) -> None:
        """Called by ros_bridge when a new SLAM pose arrives."""
        pass

    def get_action_history(self, n: int = 5) -> list[ActionRecord]:
        """Return the last n completed actions."""
        pass

    def get_slam_snapshot(self) -> SlamSnapshot | None:
        """Return latest SLAM pose, or None if not yet received."""
        pass

    def to_prompt_text(self) -> str:
        """Render current state as a concise text block for the [STATE] prompt section."""
        pass
