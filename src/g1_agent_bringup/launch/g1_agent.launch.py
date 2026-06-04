import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource
from launch.conditions import UnlessCondition
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    nav_share = get_package_share_directory("g1_navigation")
    motion_share = get_package_share_directory("g1_motion_modes")
    brain_share = get_package_share_directory("g1_agent_brain")

    sim_arg = DeclareLaunchArgument(
        "sim", default_value="false",
        description="Run against Isaac Sim (use_sim_time, skip hardware drivers)")

    sonic_interface_arg = DeclareLaunchArgument(
        "sonic_interface", default_value="enp37s0f0",
        description="Network interface for SONIC DDS communication")

    sim = LaunchConfiguration("sim")

    nav_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav_share, "launch", "g1_nav.launch.py")
        ),
        launch_arguments={"sim": sim}.items(),
    )

    motion_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(motion_share, "launch", "motion_modes.launch.py")
        ),
        launch_arguments={"sonic_interface": LaunchConfiguration("sonic_interface")}.items(),
    )

    agent_launch = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(
            os.path.join(brain_share, "launch", "agent.launch.xml")
        )
    )

    foxglove = Node(
        package="foxglove_bridge",
        executable="foxglove_bridge",
        name="foxglove_bridge",
        output="log",
        arguments=["--ros-args", "--log-level", "FATAL"],
        condition=UnlessCondition(sim),
    )

    return LaunchDescription([
        sim_arg,
        sonic_interface_arg,
        SetParameter(name="use_sim_time", value=PythonExpression(["'", sim, "' == 'true'"])),
        nav_launch,
        motion_launch,
        agent_launch,
        foxglove,
    ])
