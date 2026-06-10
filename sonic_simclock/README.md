# SONIC sim-clock override

Makes the GR00T-WholeBodyControl deploy binary (`g1_deploy_onnx_ref`) run on
**simulated time** instead of the wall clock, so it stays stable when the
simulator runs slower or faster than real time (0.5x, 2x, jittery, …).

Upstream issue: https://github.com/NVlabs/GR00T-WholeBodyControl/issues/177

## Why

The stock binary paces its four loops (Input 100 Hz, Control 50 Hz, Planner
10 Hz, CommandWriter 500 Hz) with wall-clock timers (unitree SDK
`CreateRecurrentThreadEx` → timerfd) and checks lowstate freshness against
`std::chrono::steady_clock` (50 ms late / 500 ms absent thresholds). Its
observation history is **tick-indexed** (one entry per Control tick). Against
a sim at real-time-factor ≠ 1, ticks no longer correspond to 20 ms of
*simulated* time, the history spans the wrong timespan, staleness trips, and
the policy collapses.

## How

Surgical, env-gated source patch (`gear_sonic_simclock.patch` + `sim_clock.hpp`):

- `simclock::now()` replaces `std::chrono::steady_clock::now()` in the deploy
  code (loop logic, staleness checks, `DataBuffer` timestamps, ROS2 input
  watchdogs). Returns simulated time when enabled, real time otherwise.
- `simclock::CreateLoopThread(...)` replaces the four
  `CreateRecurrentThreadEx(...)` call sites. When enabled, loops are paced on
  simulated time with absolute deadlines (chunked real sleeps ≤ 2 ms, scaled
  by the current rate estimate); when disabled it delegates to the unitree
  implementation unchanged.
- Simulated time comes from a 64-byte shared-memory seqlock page
  (`SIM_CLOCK_SHM=/dev/shm/sonic_sim_clock`) written by `simclock_daemon.py`,
  a sidecar that subscribes to the simulator's ROS2 `/clock` and records
  `{sim_ns, mono_ns_at_receipt, rate}`. The reader extrapolates between
  updates with the rate estimate, clamps monotonically, and **freezes** if
  updates stop (sim paused/killed) instead of running away on the wall clock.

DDS middlewares (FastDDS/rclcpp, the embedded CycloneDDS) are deliberately
left on the real clock — discovery, liveliness and heartbeats keep their
wall-time semantics, which an LD_PRELOAD-style whole-process warp would break
(at 0.5x, scaled SPDP announcements outrun the advertised participant lease
and peers drop the participant).

Without `SIM_CLOCK_SHM` in the environment the patched binary behaves
identically to stock — safe for real-robot deployments.

## Use

```bash
# 0. host: stage sources + start the agent container (or use run_sonic_agent.sh --sim)
docker cp /tmp/groot-wbc/gear_sonic_deploy engram-agent-sonic:/opt/groot-src/gear_sonic_deploy

# 1. build the patched binary (inside the container, one-off, ~minutes)
bash /ros2_ws/sonic_simclock/build_sonic_simclock.sh
#    -> installs /opt/sonic/g1_deploy_onnx_ref_simclock (stock binary untouched)

# 2. with the Isaac sim serving (publishing /clock + rt/lowstate):
bash /ros2_ws/sonic_simclock/run_sonic_simclock.sh        # daemon + patched binary

# 3. drive it (another shell in the container):
python3 /ros2_ws/scripts/sonic_wbc_drive.py --vx 0.4 --walk-secs 12
```

Sim side (simulation-platform repo, branch sonic-integration): serve with
`--rtf 0.5|1.0|2.0` to pick the real-time factor;
`BAND_RELEASE_AFTER_CMD_S=6` releases the pelvis elastic band 6 sim-seconds
after the first lowcmd; `REC_FIXED_DIR=...` records fixed-camera PNGs.

## Files

| file | role |
|---|---|
| `sim_clock.hpp` | the clock + sim-paced loop thread (header-only, goes into the deploy source tree) |
| `gear_sonic_simclock.patch` | wires it into `g1_deploy_onnx_ref.cpp`, `utils.hpp`, `ros2_input_handler.hpp` (vs upstream `a9d20b2`) |
| `simclock_daemon.py` | ROS2 `/clock` → shm seqlock sidecar |
| `build_sonic_simclock.sh` | in-container build + install |
| `run_sonic_simclock.sh` | daemon + patched binary launcher |
