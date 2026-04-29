import logging
from enum import Enum

from agent.interaction.ros_bridge import RobotState, RosBridge

logger = logging.getLogger(__name__)


class ActionStatus(Enum):
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


class Monitor:
    """Polls robot state from RosBridge and decides if the current action is healthy.

    The executor tells the monitor what motion is active via set_active_motion().
    Each check() call reads the latest RobotState and applies motion-specific
    failure criteria (e.g. walking checks obstacles, all actions check tilt).
    """

    def __init__(self, ros_bridge: RosBridge):
        self._ros_bridge = ros_bridge
        self._active_motion: str = "stop"

    def set_active_motion(self, motion: str) -> None:
        self._active_motion = motion

    def get_active_motion(self) -> str:
        return self._active_motion

    def check(self) -> ActionStatus:
        """Return RUNNING, DONE, or FAILED based on current robot state."""
        state = self._ros_bridge.get_robot_state()

        if self._check_critical_fault(state):
            return ActionStatus.FAILED

        if self._active_motion in ("walk", "walk_to"):
            if self._check_walk_fault(state):
                return ActionStatus.FAILED

        if self._active_motion == "nav_goal":
            return self._check_nav_status(state)

        return ActionStatus.RUNNING

    def _check_critical_fault(self, state: RobotState) -> bool:
        """Faults that fail ANY action: falls, joint faults."""
        #TODO: implement thresholds
        # - abs(state.roll) > ROLL_LIMIT or abs(state.pitch) > PITCH_LIMIT → fallen
        # - state.joint_fault → hardware fault
        return False

    def _check_walk_fault(self, state: RobotState) -> bool:
        """Walk-specific: obstacles too close ahead."""
        #TODO: implement thresholds
        # - state.nearest_obstacle_distance < MIN_CLEARANCE → blocked
        return False

    def _check_nav_status(self, state: RobotState) -> ActionStatus:
        """For nav2 goal actions: mirror nav2's own status."""
        #TODO: map nav2 statuses to ActionStatus
        # - "succeeded" → DONE
        # - "failed" / "aborted" → FAILED
        # - anything else → RUNNING
        return ActionStatus.RUNNING
