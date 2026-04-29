from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    g1_nav_share = get_package_share_directory("g1_navigation")

    livox_mid360_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "livox_mid360.launch.py")
        )
    )

    realsense_d435i_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "realsense_d435i.launch.py")
        )
    )

    robot_state = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "robot_state.launch.py")
        )
    )

    rtabmap_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "rtab.launch.py")
        )
    )

    nav2point_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "nav2point.launch.py")
        )
    )

    return LaunchDescription([
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        rtabmap_launch,
        nav2point_launch,
        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge',
            output='log',
            arguments=['--ros-args', '--log-level', 'FATAL'],
        ),
    ])
