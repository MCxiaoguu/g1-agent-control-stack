import logging

logger = logging.getLogger(__name__)


class RosBridge:
    """Subscribes to ROS topics from src/ packages and exposes latest values.

    Feeds into state.py. Runs its own subscriber threads so the planner
    always reads the most recent data without blocking on ROS.
    """

    def __init__(self):
        pass

    def start(self) -> None:
        """Start ROS subscriber threads for SLAM, odometry, and nav topics."""
        pass

    def stop(self) -> None:
        pass

    def get_pose(self) -> dict:
        """Return latest robot pose from SLAM/odometry as {x, y, yaw}."""
        pass

    def get_map_summary(self) -> str:
        """Return a brief text description of the current occupancy map state."""
        pass

    def get_nav_status(self) -> str:
        """Return current nav2 status string (e.g. 'navigating', 'idle', 'failed')."""
        pass
