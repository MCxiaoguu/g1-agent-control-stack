#!/bin/bash

# --- Terminal 1: ZMQ server (conda g1-agent, talks DDS to robot) ---
(
    cd /lerobot
    unset LD_LIBRARY_PATH
    /root/miniconda3/envs/g1-agent/bin/python src/lerobot/robots/unitree_g1/run_g1_server.py --dex3
) &

# --- Terminal 2: Bridge (conda g1-agent, connects to ZMQ server) ---
(
    export LD_LIBRARY_PATH=/root/miniconda3/envs/g1-agent/lib
    source .env
    /root/miniconda3/envs/g1-agent/bin/python robot_bridge/lerobot_bridge.py
) &

# --- Terminal 3: ROS launch (system python, nav + agent nodes) ---
export PATH=/usr/bin:/usr/local/bin:$PATH
source /opt/ros/humble/setup.bash
cd /ros2_ws/g1-agent
source install/setup.bash
source .env
ros2 launch g1_agent_bringup g1_agent.launch.py