#!/bin/bash
# Run the agent's ROS 2 nav + LLM stack against the Isaac sim — the sim counterpart of
# run_agent.sh. Unlike the real robot there is NO hardware ZMQ server / lerobot bridge to
# start here: the simulation provides the sensors and the :9876 motion bridge (that part lives
# on the sim-platform side), so this only brings up the agent's ROS graph.
#
# Pass `agent:=true` to also start the Gemini agent_node + dashboard (:8080); it reads
# GEMINI_API_KEY from .env. Omit it for nav-only. Re-running kills any prior launch first.
#
# Run INSIDE the agent container (sim-platform's docker-compose names it `g1-agent`):
#   docker exec -it g1-agent ./scripts/run_agent_sim.sh agent:=true
#   # or interactively:  docker exec -it g1-agent bash  ->  ./scripts/run_agent_sim.sh agent:=true

# Clean (re)start: kill any prior ros2 launch + nodes. The [r]-style bracket regex keeps the
# pattern from matching this script's own command line.
pkill -INT -f "[r]os2 launch" 2>/dev/null; sleep 3
for p in "[r]os2 launch" "[r]tabmap" "[i]cp_odometry" "[n]av2point" "[d]ijkstra" \
         "[p]ixel_to_pose" "[s]tatic_transform" "[r]obot_state_pub" "[m]otion_mode" \
         "[f]oxglove" "[a]gent_node"; do
  pkill -9 -f "$p" 2>/dev/null
done
sleep 1

export PATH=/usr/bin:/usr/local/bin:$PATH
source /opt/ros/humble/setup.bash
cd /ros2_ws
source install/setup.bash
# .env carries GEMINI_API_KEY / OPENAI_API_KEY for `agent:=true`. Gitignored; absent on the
# real robot, which is harmless (the launch just runs nav-only).
[ -f .env ] && { set -a; . ./.env; set +a; }

ros2 launch g1_agent_bringup g1_agent_sim.launch.py "$@"
