"""Sim bringup overlay — the bottom-layer swap for running the agent against Isaac Sim.

Differences vs g1_agent.launch.py (real robot):
  - NO livox_mid360 / realsense_d435i hardware drivers  (the sim publishes
    /livox/lidar and the /camera/camera/* topics directly over ROS 2).
  - NO joint_state_publisher  (the sim publishes /joint_states).
  - use_sim_time:=true everywhere (the sim publishes /clock).
  - agent_node (LLM brain) is OPT-IN via the `agent` arg (needs GEMINI_API_KEY);
    default off so navigation can be driven directly through the motion_mode_manager
    service without the LLM.

Everything else (robot_state_publisher from the URDF, rtabmap SLAM, nav2point, the
motion modes) is the SAME core code as the real robot — only the bottom layer changed.

Launch (from a built /ros2_ws, source install/setup.bash first):
    ros2 launch g1_agent_bringup g1_agent_sim.launch.py
or directly without reinstalling:
    ros2 launch src/g1_agent_bringup/launch/g1_agent_sim.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource


def generate_launch_description():
    nav_share = get_package_share_directory("g1_navigation")
    motion_share = get_package_share_directory("g1_motion_modes")
    brain_share = get_package_share_directory("g1_agent_brain")

    urdf_path = os.path.join(nav_share, "urdf", "g1_29dof_with_hand_rev_1_0.urdf")
    robot_description = ParameterValue(Command(["cat ", urdf_path]), value_type=str)

    agent_arg = DeclareLaunchArgument("agent", default_value="false",
                                      description="Start the LLM agent_node (needs GEMINI_API_KEY)")
    sonic_interface_arg = DeclareLaunchArgument(
        "sonic_interface", default_value="enp37s0f0",
        description="Network interface for the SONIC binary's DDS")
    sonic_binary_arg = DeclareLaunchArgument(
        "sonic_binary", default_value="/opt/sonic/g1_deploy_onnx_ref",
        description="SONIC deploy binary (use g1_deploy_onnx_ref_simclock + "
                    "SIM_CLOCK_SHM env for sim-time pacing)")

    robot_state = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description, "publish_frequency": 50.0}],
    )

    # ICP odometry cannot track yaw through SONIC's dynamic gait in sim
    # (measured ~10°/s while the robot spun at 30°/s — the heading loop never
    # closes and navigation limit-cycles). Use the sim's ground-truth odom
    # instead: gt_odom_bridge republishes /sim/ground_truth_odom as
    # /rtabmap/odom + the odom->pelvis TF that icp_odometry would provide.
    rtab = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav_share, "launch", "rtab.launch.py")),
        launch_arguments={"use_external_odom": "true"}.items())
    gt_odom_bridge = ExecuteProcess(
        cmd=["python3", "/ros2_ws/scripts/gt_odom_bridge.py",
             "--ros-args", "-p", "use_sim_time:=true"],
        output="log")
    nav2point = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav_share, "launch", "nav2point.launch.py")))
    motion = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(motion_share, "launch", "motion_modes.launch.py")),
        launch_arguments={
            "sonic_interface": LaunchConfiguration("sonic_interface"),
            "sonic_binary": LaunchConfiguration("sonic_binary"),
        }.items())
    agent = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(os.path.join(brain_share, "launch", "agent.launch.xml")),
        condition=IfCondition(LaunchConfiguration("agent")))

    foxglove = Node(
        package="foxglove_bridge", executable="foxglove_bridge",
        name="foxglove_bridge", output="log",
        arguments=["--ros-args", "--log-level", "FATAL"])

    # The sim g1.usd has a single torso_joint (not the URDF's waist_yaw/roll/pitch), so it
    # never publishes those joint states and robot_state_publisher CANNOT build the chain
    # pelvis -> ... -> {mid360_link, camera}. The sim instead mounts both sensors on the
    # pelvis LINK, so we publish their poses directly as static TFs from pelvis (rest-pose
    # exact; the robot stays upright). Translations match serve_g1_ros.yaml's mounts.
    # robot_state_publisher now owns pelvis -> ... -> {mid360_link, d435_link} because the
    # sim feeds the waist joints (waist_yaw/roll/pitch=0). We only add the camera OPTICAL
    # frame, which is NOT a URDF link: d435_link (ROS body, x-fwd) -> camera_color_optical_frame
    # (z-fwd, x-right, y-down) = quat (qx,qy,qz,qw) = (-0.5, 0.5, -0.5, 0.5). use_sim_time=False
    # since static transforms are timeless (avoids a bad latched stamp before /clock is up).
    cam_optical_tf = Node(
        package="tf2_ros", executable="static_transform_publisher",
        name="d435_optical_tf", output="log", parameters=[{"use_sim_time": False}],
        arguments=["0", "0", "0", "-0.5", "0.5", "-0.5", "0.5",
                   "d435_link", "camera_color_optical_frame"])

    # The sim's RTX lidar prim is flipped 180° around X (scan dome down) and
    # publishes in mid360_scan_frame; bridge it to the URDF's mid360_link.
    # Same shim as g1_nav.launch.py sim:=true (that file isn't included here).
    lidar_flip_tf = Node(
        package="tf2_ros", executable="static_transform_publisher",
        name="mid360_flip_tf", output="log", parameters=[{"use_sim_time": False}],
        arguments=["0", "0", "0", "1", "0", "0", "0",
                   "mid360_link", "mid360_scan_frame"])

    return LaunchDescription([
        SetParameter(name="use_sim_time", value=True),
        agent_arg,
        sonic_interface_arg,
        sonic_binary_arg,
        robot_state,
        cam_optical_tf,
        lidar_flip_tf,
        gt_odom_bridge,
        rtab,
        nav2point,
        motion,
        agent,
        foxglove,
    ])
