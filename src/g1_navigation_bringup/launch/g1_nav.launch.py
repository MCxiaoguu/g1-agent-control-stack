# g1_navigation_bringup/launch/g1_nav.launch.py
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import IncludeLaunchDescription
from launch.substitutions import Command
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # nav2_bringup = get_package_share_directory('nav2_bringup')
    g1_bringup_share = get_package_share_directory("g1_navigation_bringup")

    # Livox MID360
    livox_mid360_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "livox_mid360.launch.py")
        )
    )

    # Realsense D435i
    realsense_d435i_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "realsense_d435i.launch.py")
        )
    )

    # Robot state
    robot_state = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "robot_state.launch.py")
        )
    )

    # SLAM
    rtabmap_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(g1_bringup_share, "launch", "rtab.launch.py")
        )
    )

    return LaunchDescription([
        robot_state,
        realsense_d435i_launch,
        livox_mid360_launch,
        rtabmap_launch,

        # Node(
        #     package='robot_state_publisher',
        #     executable='robot_state_publisher',
        #     parameters=[{'robot_description': open('src/g1_navigation_bringup/urdf/g1.urdf').read()}]
        # ),

        # Node(
        #     package='rtabmap_odom',
        #     executable='icp_odometry',
        #     name='icp_odometry',
        #     remappings=[
        #         ('scan_cloud', '/livox/lidar'),
        #         ('odom', '/rtabmap/odom')
        #     ],
        #     parameters=[{
        #         'frame_id': 'base_link',
        #         'odom_frame_id': 'odom',
        #         'guess_frame_id': 'base_link',
        #         'wait_for_transform': 0.2
        #     }]
        # ),

        # Node(
        #     package='robot_localization',
        #     executable='ekf_node',
        #     name='ekf_filter_node',
        #     output='screen',
        #     parameters=['src/g1_navigation_bringup/config/ekf.yaml']
        # ),

        # Node(
        #     package='rtabmap_slam',
        #     executable='rtabmap',
        #     name='rtabmap',
        #     output='screen',
        #     parameters=['src/g1_navigation_bringup/config/rtabmap.yaml'],
        #     remappings=[
        #         ('rgb/image', '/camera/color/image_raw'),
        #         ('depth/image', '/camera/aligned_depth_to_color/image_raw'),
        #         ('rgb/camera_info', '/camera/color/camera_info'),
        #         ('odom', '/odometry/filtered'),
        #         ('scan_cloud', '/livox/lidar'),
        #         ('grid_map', '/map')
        #     ]
        # ),

        # Node(
        #     package='octomap_server',
        #     executable='octomap_server_node',
        #     name='octomap_server',
        #     parameters=[{
        #         'frame_id': 'map',
        #         'resolution': 0.05,
        #         'sensor_model.max_range': 8.0
        #     }],
        #     remappings=[
        #         ('cloud_in', '/rtabmap/cloud_map')
        #     ]
        # ),

        # Node(
        #     package='pointcloud_to_laserscan',
        #     executable='pointcloud_to_laserscan_node',
        #     name='pointcloud_to_laserscan',
        #     remappings=[
        #         ('cloud_in', '/livox/lidar'),
        #         ('scan', '/scan')
        #     ],
        #     parameters=[{
        #         'target_frame': 'base_link',
        #         'min_height': 0.05,
        #         'max_height': 1.2,
        #         'angle_min': -3.14,
        #         'angle_max': 3.14,
        #         'range_min': 0.15,
        #         'range_max': 8.0
        #     }]
        # ),

        # IncludeLaunchDescription(
        #     PythonLaunchDescriptionSource(
        #         os.path.join(nav2_bringup, 'launch', 'navigation_launch.py')),
        #     launch_arguments={
        #         'params_file': 'src/g1_navigation_bringup/config/nav2.yaml',
        #         'use_sim_time': 'false'
        #     }.items()
        # ),

        Node(
            package='foxglove_bridge',
            executable='foxglove_bridge',
            name='foxglove_bridge'
        )
    ])