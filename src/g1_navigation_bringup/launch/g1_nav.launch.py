from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    agent_log_only_arg = DeclareLaunchArgument(
        'agent_log_only', default_value='false',
        description='Suppress non-agent node output (set to true for cleaner agent logs)'
    )

    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")

    livox_mid360_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "livox_mid360.launch.py")
        )
    )

    realsense_d435i_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "realsense_d435i.launch.py")
        )
    )

    robot_state = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "robot_state.launch.py")
        )
    )

    rtabmap_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "rtab.launch.py")
        )
    )

    motion_primitives_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("motion_primitives"),
                "launch", "motion.launch.xml",
            )
        )
    )

    agent_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("g1_agent"),
                "launch", "agent.launch.xml",
            )
        )
    )

    agent_log_only = LaunchConfiguration('agent_log_only')

    nav_output = 'log'  # always log nav nodes to file, not screen
    foxglove_output = 'log'

    # Nav2point (Dijkstra planner + path follower)
    nav2point_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("g1_nav2point"),
                "launch", "nav2point.launch.py"
            )
        )
    )

    return LaunchDescription([
        agent_log_only_arg,
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        rtabmap_launch,
        # nav2_launch,
        nav2point_launch,
        motion_primitives_launch,
        agent_launch,
        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge'
        ),
    ])
        
