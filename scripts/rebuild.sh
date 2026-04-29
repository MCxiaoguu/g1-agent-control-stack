#!/bin/bash
# Rebuild all agent packages inside the docker container.
# Usage: docker exec ros2-humble-dev bash /ros2_ws/agent_design/scripts/rebuild.sh

set -e
export PATH=/usr/bin:/usr/local/bin:$PATH
source /opt/ros/humble/setup.bash
cd /ros2_ws/agent_design

# msgs need non-symlink build (cmake)
colcon build --packages-select g1_agent_msgs --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3

source install/setup.bash

# python packages with symlink (no rebuild needed for python edits after this)
colcon build --symlink-install --packages-select g1_agent motion_primitives g1_navigation_bringup --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3

source install/setup.bash
echo "Build complete."
