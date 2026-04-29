#!/bin/bash
# Send killswitch to nav_joy_bridge to stop all motion.
# Usage: bash scripts/kill_motion.sh

echo "Sending killswitch..."
ros2 topic pub --once /killswitch std_msgs/msg/Empty '{}' && echo "Killswitch sent successfully." || echo "Failed to send killswitch."
