#!/bin/bash

# run this inside the docker container
cd /ros2_ws
source /opt/ros/humble/setup.bash
ldconfig
colcon build --packages-select livox_ros_driver2 --cmake-args -DROS_EDITION=ROS2 -DDISTRO_ROS=humble -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
colcon build --symlink-install --packages-skip livox_ros_driver2
source install/setup.bash