from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler
from launch.conditions import UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    g1_nav_share = get_package_share_directory("g1_navigation")

    # When true (sim), the simulator publishes exact /rtabmap/odom + odom->base TF, so we
    # skip icp_odometry (lidar ICP under-scales ground-dominated scans). Default false =
    # real-robot lidar-ICP odometry. rtabmap/wait_for_odom consume /rtabmap/odom either way.
    use_external_odom = LaunchConfiguration("use_external_odom")

    wait_for_camera = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "until ros2 topic info /camera/camera/aligned_depth_to_color/image_raw 2>/dev/null | grep -q 'Type:'; do sleep 1; done"
        ],
        output="log",
    )

    wait_for_livox = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "until ros2 topic info /livox/lidar 2>/dev/null | grep -q 'Type:'; do sleep 1; done"
        ],
        output="log",
    )

    wait_for_odom = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "until ros2 topic info /rtabmap/odom 2>/dev/null | grep -q 'Type:'; do sleep 1; done"
        ],
        output="log",
    )

    wait_for_cloud = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "until ros2 topic info /cloud_obstacles 2>/dev/null | grep -q 'Type:'; do sleep 1; done"
        ],
        output="log",
    )

    icp_odometry = Node(
        package="rtabmap_odom",
        executable="icp_odometry",
        name="icp_odometry",
        output="screen",
        condition=UnlessCondition(use_external_odom),
        arguments=['--ros-args', '--log-level', 'icp_odometry:=WARN'],
        parameters=[
            os.path.join(g1_nav_share, "config", "rtabmap_odom.yaml")
        ],
        remappings=[
            ("scan_cloud", "/livox/lidar"),
            ("odom", "/rtabmap/odom"),
        ],
    )

    rtabmap = Node(
        package="rtabmap_slam",
        executable="rtabmap",
        name="rtabmap",
        output="screen",
        arguments=['--ros-args', '--log-level', 'rtabmap:=WARN'],
        parameters=[
            os.path.join(g1_nav_share, "config", "rtabmap.yaml")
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
        DeclareLaunchArgument("use_external_odom", default_value="false"),
        # ICP odometry needs lidar, so wait for that first
        wait_for_livox,

        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_livox,
                on_exit=[
                    icp_odometry,
                    wait_for_camera,
                ],
            )
        ),

        # rtabmap SLAM needs odom + camera
        RegisterEventHandler(
            OnProcessExit(
                target_action=wait_for_camera,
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
                    wait_for_cloud,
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
