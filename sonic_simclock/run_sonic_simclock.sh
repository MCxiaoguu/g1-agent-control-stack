#!/bin/bash
# Run the sim-clock-patched SONIC deploy binary against the Isaac sim.
#
# Starts the /clock->shm sidecar (simclock_daemon.py), then the patched
# binary with SIM_CLOCK_SHM set so all its control loops and staleness
# checks pace on simulated time. Either process dying tears down the pair
# (a dead daemon silently freezes the binary's clock otherwise).
#
# Usage (inside the engram-agent-sonic container, sim already serving):
#   bash /ros2_ws/sonic_simclock/run_sonic_simclock.sh [dds-interface]
set -eo pipefail  # no -u: ROS setup.bash trips on unbound variables

# DDS interface for the binary's embedded CycloneDDS (lowstate/lowcmd).
# Default: the host's default-route interface (container runs --network host).
IFACE=${1:-$(ip route show default | awk '{print $5; exit}')}
SHM=${SIM_CLOCK_SHM:-/dev/shm/sonic_sim_clock}
BIN=${SONIC_BIN:-/opt/sonic/g1_deploy_onnx_ref_simclock}

source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# Match the sim's /clock domain (default 0; override to run isolated from a
# parallel sim pipeline on the same host).
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
# Keep TRT/ONNX inference off the GPU Isaac renders on (host has 3).
export CUDA_VISIBLE_DEVICES=${SONIC_GPU:-1}
export LD_LIBRARY_PATH="/opt/sonic/lib:/cyclonedds/install/lib:/opt/TensorRT/lib:/opt/onnxruntime/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

echo "[run] starting simclock daemon (shm=$SHM)"
rm -f "$SHM"
python3 "$(dirname "${BASH_SOURCE[0]}")/simclock_daemon.py" --shm "$SHM" &
DAEMON_PID=$!

# Wait for the daemon to create the seeded page (binary also waits, but
# failing here gives a clearer message).
for _ in $(seq 1 50); do
    [ -s "$SHM" ] && break
    kill -0 "$DAEMON_PID" 2>/dev/null || { echo "[run] daemon died on startup"; exit 1; }
    sleep 0.1
done
[ -s "$SHM" ] || { echo "[run] daemon never created $SHM"; kill "$DAEMON_PID"; exit 1; }

echo "[run] starting $BIN on interface $IFACE (sim clock enabled)"
SIM_CLOCK_SHM="$SHM" "$BIN" "$IFACE" \
    /opt/sonic/policy/release/model_decoder.onnx \
    /opt/sonic/reference/example/ \
    --encoder-file /opt/sonic/policy/release/model_encoder.onnx \
    --obs-config /opt/sonic/policy/release/observation_config.yaml \
    --planner-file /opt/sonic/planner/target_vel/V2/planner_sonic.onnx \
    --input-type ros2 \
    --output-type ros2 \
    --disable-crc-check &
BIN_PID=$!

trap 'kill $DAEMON_PID $BIN_PID 2>/dev/null || true' EXIT INT TERM

# Tear down the pair when either side exits.
wait -n "$DAEMON_PID" "$BIN_PID"
STATUS=$?
if kill -0 "$BIN_PID" 2>/dev/null; then
    echo "[run] simclock daemon EXITED (status $STATUS) — stopping the binary (frozen clock)"
else
    echo "[run] binary exited (status $STATUS) — stopping the daemon"
fi
exit $STATUS
