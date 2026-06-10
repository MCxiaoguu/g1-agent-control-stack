#!/bin/bash
# Build the sim-clock-patched SONIC deploy binary INSIDE the engram-agent-sonic
# container and install it as /opt/sonic/g1_deploy_onnx_ref_simclock.
#
# The stock binary at /opt/sonic/g1_deploy_onnx_ref is left untouched.
#
# Source resolution order:
#   1. $SONIC_SRC_ROOT (a GR00T-WholeBodyControl checkout)
#   2. /opt/groot-src  (e.g. docker cp'd from the host)
#   3. fresh clone pinned to $GROOT_COMMIT
#
# Usage (inside the container):
#   bash /ros2_ws/sonic_simclock/build_sonic_simclock.sh
set -eo pipefail  # no -u: ROS setup.sh trips on unbound variables

GROOT_COMMIT=${GROOT_COMMIT:-a9d20b2ac0949244d94461a1a3263f38c5027c4a}
SRC_ROOT=${SONIC_SRC_ROOT:-/opt/groot-src}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="$HERE/gear_sonic_simclock.patch"

if [ ! -d "$SRC_ROOT/gear_sonic_deploy" ]; then
    echo "[build] No source at $SRC_ROOT — cloning GR00T-WholeBodyControl @ ${GROOT_COMMIT:0:9}"
    git clone --filter=blob:none https://github.com/NVlabs/GR00T-WholeBodyControl.git "$SRC_ROOT"
    git -C "$SRC_ROOT" checkout "$GROOT_COMMIT"
    # The repo LFS-tracks *.so* (incl. the vendored CycloneDDS libs the link
    # needs); without a pull, checkout leaves ASCII pointer files and the
    # build dies with "file format not recognized" at link time.
    git -C "$SRC_ROOT" lfs install --local
    git -C "$SRC_ROOT" lfs pull --include "gear_sonic_deploy/thirdparty/**"
fi

cd "$SRC_ROOT"
if grep -q "simclock::CreateLoopThread" gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp; then
    echo "[build] Patch already applied"
else
    echo "[build] Applying $PATCH"
    patch -p1 --forward < "$PATCH"
fi
# Always sync the header so iterating on sim_clock.hpp alone rebuilds cleanly.
cp "$HERE/sim_clock.hpp" gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/sim_clock.hpp

echo "[build] Configuring (HAS_ROS2=1, Release)"
source /opt/ros/humble/setup.sh
export HAS_ROS2=1
cmake -S gear_sonic_deploy -B gear_sonic_deploy/build -DCMAKE_BUILD_TYPE=Release
# A configure that silently misses rclcpp produces a binary without the ros2
# input/output handlers — fail here instead of at runtime.
grep -q "rclcpp_DIR" gear_sonic_deploy/build/CMakeCache.txt \
    || { echo "[build] FATAL: ROS2 (rclcpp) not detected by cmake"; exit 1; }
echo "[build] Building"
cmake --build gear_sonic_deploy/build -j"$(nproc)"

BIN=gear_sonic_deploy/target/release/g1_deploy_onnx_ref
test -f "$BIN"
cp "$BIN" /opt/sonic/g1_deploy_onnx_ref_simclock
echo "[build] Installed /opt/sonic/g1_deploy_onnx_ref_simclock"
