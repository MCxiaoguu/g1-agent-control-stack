#!/bin/bash
# Rebuild all agent packages inside the docker container.
# Usage: docker exec ros2-humble-dev bash /ros2_ws/agent_design/scripts/rebuild.sh

set -e
export PATH=/usr/bin:/usr/local/bin:$PATH
source /opt/ros/humble/setup.bash

# msgs need non-symlink build (cmake)
colcon build --packages-select g1_agent_msgs --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash

# build livox
ldconfig
colcon build --packages-select livox_ros_driver2 --cmake-args -DROS_EDITION=ROS2 -DDISTRO_ROS=humble -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash

# build remaining packages (no rebuild needed for python edits after this)
colcon build --symlink-install --packages-skip livox_ros_driver2 g1_agent_msgs --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash

echo "Build complete."
