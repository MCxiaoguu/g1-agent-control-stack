import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")

    user_config_path = os.path.join(
        g1_bringup_share,
        "config",
        "MID360_config.json",
    )

    livox_ros2_params = [
        {"xfer_format": 0},
        {"multi_topic": 0},
        {"data_src": 0},
        {"publish_freq": 10.0},
        {"output_data_type": 0},
        {"frame_id": "mid360_link"},
        {"lvx_file_path": "/tmp/livox_test.lvx"},
        {"user_config_path": user_config_path},
        {"cmdline_input_bd_code": "livox0000000001"},
    ]

    return LaunchDescription([
        Node(
            package="livox_ros_driver2",
            executable="livox_ros_driver2_node",
            name="livox_lidar_publisher",
            output="screen",
            parameters=livox_ros2_params,
            remappings=[
                ('/livox/lidar', '/livox/lidar_raw'),
            ]
        ),
        Node(
            package='g1_pointcloud_tools',
            executable='mirror_livox_y',
            name='mirror_livox_y',
            output='screen',
            parameters=[{
                'input_topic': '/livox/lidar_raw',
                'output_topic': '/livox/lidar',
                'output_frame': 'mid360_link',
            }]
        ),
    ])
