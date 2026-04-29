import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ActionStatus(Enum):
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    nearest_obstacle_distance: float = float("inf")
    nearest_obstacle_angle: float = 0.0
    joint_fault: bool = False
    nav_status: str = "idle"


class Monitor:
    """Polls robot state and decides if the current action is healthy.

    Robot state is updated externally via update_state() — called by
    agent_node from ROS topic callbacks.
    """

    def __init__(self):
        self._state = RobotState()
        self._active_motion: str = "stop"

    def update_state(self, state: RobotState) -> None:
        self._state = state

    def set_active_motion(self, motion: str) -> None:
        self._active_motion = motion

    def get_active_motion(self) -> str:
        return self._active_motion

    def check(self) -> ActionStatus:
        state = self._state

        if self._check_critical_fault(state):
            return ActionStatus.FAILED

        if self._active_motion in ("walk", "walk_to"):
            if self._check_walk_fault(state):
                return ActionStatus.FAILED

        if self._active_motion == "nav_goal":
            return self._check_nav_status(state)

        return ActionStatus.RUNNING

    def _check_critical_fault(self, state: RobotState) -> bool:
        # TODO: implement thresholds
        return False

    def _check_walk_fault(self, state: RobotState) -> bool:
        # TODO: implement thresholds
        return False

    def _check_nav_status(self, state: RobotState) -> ActionStatus:
        # TODO: map nav2 statuses to ActionStatus
        return ActionStatus.RUNNING
