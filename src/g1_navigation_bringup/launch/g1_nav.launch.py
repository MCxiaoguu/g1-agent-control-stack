# g1_navigation_bringup/launch/g1_nav.launch.py
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import IncludeLaunchDescription
from launch.substitutions import Command
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # nav2_bringup = get_package_share_directory('nav2_bringup')
    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")

    # Livox MID360
    livox_mid360_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "livox_mid360.launch.py")
        )
    )

    # Realsense D435i
    realsense_d435i_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "realsense_d435i.launch.py")
        )
    )

    # Robot state
    robot_state = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "robot_state.launch.py")
        )
    )

    # SLAM
    rtabmap_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "rtab.launch.py")
        )
    )

    # TODO: replace g1pilot with Nav2 later on. That will be more robust
    # # Nav2
    # nav2_launch = IncludeLaunchDescription(
    #     PythonLaunchDescriptionSource(
    #         os.path.join(g1_bringup_share, "launch", "nav2.launch.py")
    #     )
    # )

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
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        rtabmap_launch,
        # nav2_launch,
        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge'
        ),
        nav2point_launch,
    ])