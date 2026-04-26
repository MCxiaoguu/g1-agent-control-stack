import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")
    nav2_bringup = get_package_share_directory("nav2_bringup")
    nav2_params = os.path.join(g1_bringup_share, "config", "nav2.yaml")

    wait_for_odom_warmup = ExecuteProcess(
        cmd=[
            "bash", "-lc",
            "for i in $(seq 1 20); do ros2 topic echo --once /rtabmap/odom >/dev/null || exit 1; done"
        ],
        output="screen",
    )

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_bringup, "launch", "navigation_launch.py")
        ),
        launch_arguments={
            "params_file": nav2_params,
            "use_sim_time": "false",
        }.items(),
    )

    return LaunchDescription([
        wait_for_odom_warmup,
        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_odom_warmup,
                on_exit=[nav2_launch],
            )
        ),
    ])
