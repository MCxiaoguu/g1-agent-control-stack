import logging
from enum import Enum
from agent.interaction.robot_interface import RobotInterface

logger = logging.getLogger(__name__)


class ActionStatus(Enum):
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


class Monitor:
    """Low-level loop: watches an in-progress action and reports its status."""

    def __init__(self, robot: "RobotInterface"):
        pass

    def check(self) -> ActionStatus:
        """Return RUNNING, DONE, or FAILED based on current robot state."""
        #TODO: requires critical design
        pass

    def report(self, status: ActionStatus) -> None:
        """Send status back up to the high-level loop."""
        pass
