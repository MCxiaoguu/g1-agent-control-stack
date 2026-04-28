from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    realsense = get_package_share_directory('realsense2_camera')

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(realsense, 'launch', 'rs_launch.py')),
            launch_arguments={
                'enable_color': 'true',
                'enable_depth': 'true',
                'align_depth.enable': 'true',
                'enable_gyro': 'true',
                'enable_accel': 'true',
                'unite_imu_method': '2',
                'pointcloud.enable': 'true',
                'base_frame_id': 'd435_link',
                'publish_tf': 'true',
                'log_level': 'fatal',
            }.items()
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='d435_to_realsense_camera_tf',
            output='log',
            arguments=['0', '0', '0', '0', '0', '0', 'd435_link', 'camera_d435_link',
                        '--ros-args', '--log-level', 'FATAL'],
        ),
    ])