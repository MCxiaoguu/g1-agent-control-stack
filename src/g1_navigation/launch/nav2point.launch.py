import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("g1_navigation")
    params_file = os.path.join(pkg_share, "config", "nav2point.yaml")

    wait_for_odom = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "until ros2 topic info /rtabmap/odom 2>/dev/null | grep -q 'Type:'; do sleep 1; done"
        ],
        output="screen",
    )

    wait_for_map = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "until ros2 topic info /map 2>/dev/null | grep -q 'Type:'; do sleep 1; done"
        ],
        output="screen",
    )

    dijkstra_node = Node(
        package="g1_navigation",
        executable="dijkstra_planner",
        name="dijkstra_planner",
        output="screen",
        parameters=[params_file],
    )

    nav2point_node = Node(
        package="g1_navigation",
        executable="nav2point",
        name="nav2point",
        output="screen",
        parameters=[params_file],
    )

    pixel_to_pose_params = os.path.join(pkg_share, "config", "pixel_to_pose.yaml")

    pixel_to_pose_node = Node(
        package="g1_navigation",
        executable="pixel_to_pose",
        name="pixel_to_pose",
        output="screen",
        parameters=[pixel_to_pose_params],
    )

    return LaunchDescription([
        wait_for_odom,

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_odom,
                on_exit=[wait_for_map],
            )
        ),

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_map,
                on_exit=[dijkstra_node, nav2point_node, pixel_to_pose_node],
            )
        ),
    ])
