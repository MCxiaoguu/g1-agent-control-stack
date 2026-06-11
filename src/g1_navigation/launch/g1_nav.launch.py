import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    g1_nav_share = get_package_share_directory("g1_navigation")

    sim_arg = DeclareLaunchArgument("sim", default_value="false")
    sim = LaunchConfiguration("sim")

    livox_mid360_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "livox_mid360.launch.py")
        ),
        condition=UnlessCondition(sim),
    )

    realsense_d435i_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_nav_share, "launch", "realsense_d435i.launch.py")
        ),
        condition=UnlessCondition(sim),
    )

    # The realsense driver publishes d435_link -> camera_color_optical_frame at runtime.
    # In sim the driver isn't running, so we publish this static TF ourselves.
    # d435_link (ROS body, x-fwd) -> camera_color_optical_frame (z-fwd, x-right, y-down)
    cam_optical_tf = Node(
        package="tf2_ros", executable="static_transform_publisher",
        name="d435_optical_tf", output="log",
        parameters=[{"use_sim_time": False}],
        arguments=["0", "0", "0", "-0.5", "0.5", "-0.5", "0.5",
                   "d435_link", "camera_color_optical_frame"],
        condition=IfCondition(sim),
    )

    # The RTX lidar prim is flipped 180° around X so the scan dome points down.
    # Publish a static TF from mid360_link to the flipped frame so the point cloud
    # is interpreted correctly (180° around X = quat xyzw: 1 0 0 0).
    lidar_flip_tf = Node(
        package="tf2_ros", executable="static_transform_publisher",
        name="mid360_flip_tf", output="log",
        parameters=[{"use_sim_time": False}],
        arguments=["0", "0", "0", "1", "0", "0", "0",
                   "mid360_link", "mid360_scan_frame"],
        condition=IfCondition(sim),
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

    use_sim_time = SetParameter(
        name="use_sim_time", value=True, condition=IfCondition(sim)
    )

    return LaunchDescription([
        sim_arg,
        use_sim_time,
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        cam_optical_tf,
        lidar_flip_tf,
        rtabmap_launch,
        nav2point_launch,
    ])
