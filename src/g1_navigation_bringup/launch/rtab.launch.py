from launch import LaunchDescription
from launch.actions import ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")

    wait_for_camera = ExecuteProcess(
        cmd=[
            "bash", "-lc",
            "ros2 topic echo --once /camera/camera/aligned_depth_to_color/image_raw >/dev/null"
        ],
        output="log",
    )

    wait_for_livox = ExecuteProcess(
        cmd=[
            "bash", "-lc",
            "ros2 topic echo --once /livox/lidar >/dev/null"
        ],
        output="log",
    )

    wait_for_odom = ExecuteProcess(
        cmd=[
            "bash", "-lc",
            "ros2 topic echo --once /rtabmap/odom >/dev/null"
        ],
        output="log",
    )

    wait_for_cloud = ExecuteProcess(
        cmd=[
            "bash", "-lc",
            "ros2 topic echo --once /cloud_obstacles >/dev/null"
        ],
        output="log",
    )

    rgbd_odometry = Node(
        package="rtabmap_odom",
        executable="rgbd_odometry",
        name="rgbd_odometry",
        output="log",
        arguments=['--ros-args', '--log-level', 'FATAL'],
        parameters=[
            os.path.join(g1_bringup_share, "config", "rtabmap_odom.yaml")
        ],
        remappings=[
            ("rgb/image", "/camera/camera/color/image_raw"),
            ("depth/image", "/camera/camera/aligned_depth_to_color/image_raw"),
            ("rgb/camera_info", "/camera/camera/color/camera_info"),
            ("odom", "/rtabmap/odom"),
        ],
    )

    rtabmap = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap",
        output="log",
        arguments=['--ros-args', '--log-level', 'FATAL'],
        parameters=[
            os.path.join(g1_bringup_share, "config", "rtabmap.yaml")
        ],
        remappings=[
            ("rgb/image", "/camera/camera/color/image_raw"),
            ("depth/image", "/camera/camera/aligned_depth_to_color/image_raw"),
            ("rgb/camera_info", "/camera/camera/color/camera_info"),
            ("odom", "/rtabmap/odom"),
            ("scan_cloud", "/livox/lidar"),
            ("grid_map", "/map"),
        ],
    )

    octomap_server = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        output='log',
        arguments=['--ros-args', '--log-level', 'FATAL'],
        parameters=[{
            'frame_id': 'map',
            'resolution': 0.05,
            'sensor_model.max_range': 8.0,
            'latch': False,
        }],
        remappings=[
            ('cloud_in', '/cloud_obstacles'),
        ],
    )

    return LaunchDescription([
        wait_for_camera,

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_camera,
                on_exit=[
                    rgbd_odometry,
                    wait_for_livox,
                ],
            )
        ),

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_livox,
                on_exit=[
                    wait_for_odom,
                ],
            )
        ),

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_odom,
                on_exit=[
                    rtabmap,
                    wait_for_cloud
                ],
            )
        ),

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_cloud,
                on_exit=[
                    octomap_server,
                ],
            )
        ),
    ])