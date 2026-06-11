#!/usr/bin/env bash
# One-command bringup: streaming Isaac Sim + SONIC engagement + nav stack + agent.
#
# Runs from the HOST. Orchestrates both containers through docker exec:
#   1. tear down old sim serve + agent processes (keeps the simclock daemon)
#   2. launch the sim (WebRTC streaming on by default; client -> <host-ip>:49100)
#   3. launch the agent stack (g1_agent_sim.launch.py: SONIC binary, manager,
#      gt_odom_bridge, rtabmap, nav2point, agent_node, foxglove :8765)
#   4. engage the SONIC policy (keeper + single quiet-window toggle, verified
#      via the binary log) and stabilize against the elastic band
#   5. soft-release the band (3 sim-s wrench ramp) and restart the manager
#   6. verify the nav chain (odom -> map TF -> /map)
#
# Usage:
#   ./sim_bringup.sh              # streaming on (default)
#   ./sim_bringup.sh --no-stream  # headless
#
# Env overrides: SIM_CONTAINER, AGENT_CONTAINER, SIM_TASK, SONIC_IFACE

set -u

SIM_CONTAINER=${SIM_CONTAINER:-simulation-platform-sim-run-8f6302bcfde6}
AGENT_CONTAINER=${AGENT_CONTAINER:-engram-agent-sonic}
SIM_WS=/workareas/simulation-platform
SIM_TASK=${SIM_TASK:-tasks.warehouse_full.WarehouseFull}
SONIC_IFACE=${SONIC_IFACE:-enp37s0f0}
STREAM_FLAG=--stream
[ "${1:-}" = "--no-stream" ] && STREAM_FLAG=

smx()  { docker exec "$SIM_CONTAINER" bash -c "$1"; }
smxd() { docker exec -d "$SIM_CONTAINER" bash -c "$1"; }
asx()  { docker exec "$AGENT_CONTAINER" bash -c "$1"; }
asxd() { docker exec -d "$AGENT_CONTAINER" bash -c "$1"; }

ROS_ENV='source /opt/ros/humble/setup.bash; export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=0;'
AGENT_ENV='cd /ros2_ws; source /opt/ros/humble/setup.bash; source install/setup.bash; source .env;
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=0 SIM_CLOCK_SHM=/dev/shm/sonic_sim_clock;
export LD_LIBRARY_PATH=/opt/sonic/lib:/cyclonedds/install/lib:/opt/TensorRT/lib:/opt/onnxruntime/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH;
export CUDA_VISIBLE_DEVICES=1;'

echo "[1/6] tearing down old processes"
smx "ps aux | grep '[m] cli' | awk '{print \$2}' | xargs -r kill; sleep 2;
     ps aux | grep '[m] cli' | awk '{print \$2}' | xargs -r kill -9;
     rm -f $SIM_WS/_release_band $SIM_WS/artifacts/logs/_serve_dash.log" || true
asx "rm -f /tmp/send_toggle /tmp/keeper_stop /root/.ros/rtabmap.db;
     ps aux | grep -E '[g]1_deploy_onnx|[r]os2 launch g1_agent|[m]otion_mode_manager|[r]tabmap|[a]gent_node|[g]t_odom_bridge|[t]oggle_keeper|[i]cp_odometry|[d]ijkstra_planner|[p]ixel_to_pose|[o]ctomap|[f]oxglove|[r]obot_state_pub|[s]onic_state_bridge' \
       | grep -v defunct | awk '{print \$2}' | xargs -r kill; sleep 3;
     ps aux | grep -E '[a]gent_node|[m]otion_mode|[r]tabmap|[o]ctomap' | grep -v defunct | awk '{print \$2}' | xargs -r kill -9" || true

echo "[2/6] starting simclock daemon (if not already running)"
asx "ps aux | grep -q '[s]imclock_daemon' && echo '  daemon already running'" || \
asxd "$ROS_ENV rm -f /dev/shm/sonic_sim_clock;
      python3 /ros2_ws/sonic_simclock/simclock_daemon.py --shm /dev/shm/sonic_sim_clock > /tmp/simclock_daemon.log 2>&1"

echo "[3/6] launching sim (${STREAM_FLAG:-headless})"
smxd "cd $SIM_WS && export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib &&
      PYTHONPATH=.:src PYTHONUNBUFFERED=1 SIM_DEVICE=cpu STATE_PUB_EVERY=2 SIM_SKIP_LOWCMD_CRC=1 ROS_DOMAIN_ID=0 \
      BAND_RELEASE_FILE=$SIM_WS/_release_band \
      /workspace/isaaclab/isaaclab.sh -p -m cli --task $SIM_TASK --robot g1 --serve $STREAM_FLAG --rtf 1.0 \
      > artifacts/logs/_serve_dash.log 2>&1"
echo "  waiting for the sim loop to step (boot takes ~3 min)..."
until smx "grep -aq '\[loop\] step=' $SIM_WS/artifacts/logs/_serve_dash.log 2>/dev/null"; do sleep 10; done
smx "grep -a 'public endpoint' $SIM_WS/artifacts/logs/_serve_dash.log || true"

echo "[4/6] launching agent stack"
asxd "$AGENT_ENV ros2 launch g1_agent_bringup g1_agent_sim.launch.py agent:=true \
      sonic_interface:=$SONIC_IFACE sonic_binary:=/opt/sonic/g1_deploy_onnx_ref_simclock \
      > /tmp/agent_stack.log 2>&1"
echo "  waiting for the SONIC binary to receive control goals..."
until asx "grep -aq 'Control goal message received' /tmp/agent_stack.log 2>/dev/null"; do sleep 5; done

echo "[5/6] engaging the SONIC policy"
# The deploy binary's goal subscription is depth-1 and serviced ~5-10Hz, so a
# toggle interleaved with 50Hz NOOPs gets overwritten before it is read. Kill
# the manager (silences the topic), let the keeper own the stream, and send a
# single toggle followed by a 2s quiet window; verify via the binary log.
asx "ps aux | grep '[m]otion_mode_manager' | grep -v defunct | awk '{print \$2}' | xargs -r kill; sleep 2"
asxd "$ROS_ENV python3 /ros2_ws/scripts/sonic_toggle_keeper.py > /tmp/toggle_keeper.log 2>&1"
sleep 5
for try in 1 2 3 4 5; do
  asx "touch /tmp/send_toggle"
  sleep 6
  if asx "grep -aq 'toggle_policy_action: START' /tmp/agent_stack.log"; then
    echo "  policy STARTED (attempt $try)"; break
  fi
  echo "  no START yet (attempt $try)"
done
asx "grep -aq 'toggle_policy_action: START' /tmp/agent_stack.log" || { echo "ENGAGEMENT FAILED"; exit 1; }
echo "  stabilizing 35 sim-s against the band..."
until [ "$(asx "grep -ac 'Loop timing' /tmp/agent_stack.log")" -ge 35 ]; do sleep 10; done

echo "[6/6] releasing the band (soft ramp) + restoring the manager"
smx "touch $SIM_WS/_release_band"
until smx "grep -aq 'RELEASED' $SIM_WS/artifacts/logs/_serve_dash.log"; do sleep 5; done
sleep 10
asxd "$AGENT_ENV /usr/bin/python3 /ros2_ws/install/g1_motion_modes/lib/g1_motion_modes/motion_mode_manager \
      --ros-args -r __node:=motion_mode_manager -p use_sim_time:=True \
      --params-file /ros2_ws/install/g1_motion_modes/share/g1_motion_modes/config/manager.yaml > /tmp/manager.log 2>&1"
sleep 5
asx "touch /tmp/keeper_stop"

echo "verifying:"
smx "tail -1 $SIM_WS/artifacts/logs/_serve_dash.log | grep -oE 'root=.*'"
asx "$ROS_ENV timeout 12 ros2 run tf2_ros tf2_echo map pelvis --ros-args -p use_sim_time:=true 2>&1 | grep -m1 Translation" \
  && echo "nav chain OK (map -> pelvis)" || echo "WARNING: map TF not up yet (rtabmap may need a few more scans)"

echo
echo "DONE. WebRTC: connect to <host-ip>:49100 (endpoint printed above)."
echo "Foxglove: ws://<host-ip>:8765. Agent: publish to /agent_node/start then /agent_node/user_input."
