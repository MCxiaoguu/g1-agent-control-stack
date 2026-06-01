from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource
from launch_ros.actions import SetParameter
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    agent_log_only_arg = DeclareLaunchArgument(
        'agent_log_only', default_value='false',
        description='Suppress non-agent node output (set to true for cleaner agent logs)'
    )

    nav_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("g1_navigation"),
                "launch", "g1_nav.launch.py"
            )
        )
    )

    motion_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("g1_motion_modes"),
                "launch", "motion_modes.launch.xml"
            )
        )
    )

    agent_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("g1_agent_brain"),
                "launch", "agent.launch.xml"
            )
        )
    )

    return LaunchDescription([
        # NOTE (2026-06-01): Force sim time for Isaac Sim integration. The sim
        # publishes /clock and all agent nodes consume it, so RGB/depth/LiDAR/TF
        # timestamps stay coherent even if the sim runs slower than real-time.
        # This propagates to every node in the included launches (nav/motion/agent).
        # UNTESTED so far — if SLAM/TF timing misbehaves this is the first knob to
        # debug; set value=False to revert to wall-clock time for the real robot.
        SetParameter(name='use_sim_time', value=True),
        agent_log_only_arg,
        nav_launch,
        motion_launch,
        agent_launch,
    ])
