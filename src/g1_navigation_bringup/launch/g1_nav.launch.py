from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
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

    return LaunchDescription([
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        rtabmap_launch,
        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge',
        ),
        motion_primitives_launch,
        agent_launch,
    ])
