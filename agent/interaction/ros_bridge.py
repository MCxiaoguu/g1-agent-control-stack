import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)
#TODO: requires implementation w/ c.f. on those ROS packages

@dataclass
class RobotState:
    """Snapshot of low-level robot state from ROS topics.

    Populated by RosBridge subscribers. The monitor reads this
    each tick to decide RUNNING/DONE/FAILED.
    """
    # Pose from /odometry/filtered or /rtabmap/odom
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    # IMU orientation (roll/pitch detect falls)
    roll: float = 0.0
    pitch: float = 0.0

    # Obstacle proximity from /scan or depth
    nearest_obstacle_distance: float = float("inf")
    nearest_obstacle_angle: float = 0.0

    # Joint health
    joint_fault: bool = False

    # Nav2 action status (when using nav2 for goal navigation)
    nav_status: str = "idle"


class RosBridge:
    """Subscribes to ROS topics and exposes latest values as snapshots.

    Feeds into Monitor (via get_robot_state) and Memory (via get_slam_snapshot).
    Runs its own subscriber threads so consumers never block on ROS.
    """

    def __init__(self):
        self._state = RobotState()

    def start(self) -> None:
        """Start ROS subscriber threads for odometry, IMU, lidar, joints, nav2."""
        #TODO: subscribe to:
        #  /odometry/filtered  (nav_msgs/Odometry)  → x, y, yaw
        #  /imu/data           (sensor_msgs/Imu)     → roll, pitch
        #  /scan               (sensor_msgs/LaserScan) → nearest obstacle
        #  /joint_states        (sensor_msgs/JointState) → joint fault
        #  /navigate_to_pose/_action/status → nav_status
        # etc.
        
        logger.info("RosBridge started (subscribers are stubs)")

    def stop(self) -> None:
        #TODO: shut down subscriber threads
        pass

    def get_robot_state(self) -> RobotState:
        """Return latest robot state snapshot for the monitor."""
        #TODO: return a copy once real subscribers are filling self._state
        return self._state

    def get_pose(self) -> dict:
        """Return latest pose for SLAM memory updates."""
        return {"x": self._state.x, "y": self._state.y, "yaw": self._state.yaw}

    def get_map_summary(self) -> str:
        """Return a brief text description of the current occupancy map state."""
        #TODO: summarize /map (nav_msgs/OccupancyGrid) or /rtabmap/cloud_map
        return ""
