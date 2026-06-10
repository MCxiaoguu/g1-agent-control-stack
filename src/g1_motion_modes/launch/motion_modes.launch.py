import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    motion_share = get_package_share_directory("g1_motion_modes")
    params_file = os.path.join(motion_share, "config", "manager.yaml")

    interface_arg = DeclareLaunchArgument(
        "sonic_interface", default_value="enp37s0f0",
        description="Network interface for SONIC DDS communication")
    binary_arg = DeclareLaunchArgument(
        "sonic_binary", default_value="/opt/sonic/g1_deploy_onnx_ref",
        description="SONIC deploy binary path (sim: g1_deploy_onnx_ref_simclock "
                    "with SIM_CLOCK_SHM set in the environment)")

    sonic_interface = LaunchConfiguration("sonic_interface")

    sonic_binary = ExecuteProcess(
        cmd=[
            LaunchConfiguration("sonic_binary"),
            sonic_interface,
            "/opt/sonic/policy/release/model_decoder.onnx",
            "/opt/sonic/reference/example/",
            "--encoder-file", "/opt/sonic/policy/release/model_encoder.onnx",
            "--obs-config", "/opt/sonic/policy/release/observation_config.yaml",
            "--planner-file", "/opt/sonic/planner/target_vel/V2/planner_sonic.onnx",
            "--input-type", "ros2",
            "--output-type", "ros2",
            "--disable-crc-check",
        ],
        output="screen",
    )

    motion_mode_manager = Node(
        package="g1_motion_modes",
        executable="motion_mode_manager",
        name="motion_mode_manager",
        output="screen",
        parameters=[params_file],
    )

    sonic_state_bridge = Node(
        package="g1_motion_modes",
        executable="sonic_state_bridge",
        name="sonic_state_bridge",
        output="screen",
    )

    return LaunchDescription([
        interface_arg,
        binary_arg,
        sonic_binary,
        motion_mode_manager,
        sonic_state_bridge,
    ])
