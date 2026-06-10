#!/usr/bin/env python3
"""Drive the REAL SONIC whole-body policy via ControlPolicy/upper_body_pose (ROS2,
msgpack/ByteMultiArray) — the same channel the agent's MotionModeManager uses.

Sends ONE edge-triggered toggle_policy_action=True to START the policy, then streams a
scripted navigate_cmd / base_height / locomotion_mode trajectory. SONIC turns these into
29-DoF rt/lowcmd that the sim robot tracks. Run inside a ROS2 (fastrtps, domain 0)
container, e.g. engram-agent-sonic.

Default trajectory: stand, then walk straight ahead (good for a fixed side camera),
then stand. Override with --vx/--walk-secs/--stand-secs.
"""
from __future__ import annotations

import argparse
import time

import msgpack
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ByteMultiArray

RATE = 50.0

# locomotion_mode: 0 idle, 1 slow, 2 walk, 3 run, 4 squat, 6 kneel (SONIC planner modes)


class WBCDrive(Node):
    def __init__(self, phases, start_delay):
        super().__init__("sonic_wbc_drive")
        qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(ByteMultiArray, "ControlPolicy/upper_body_pose", qos)
        self._phases = phases
        self._start_delay = start_delay
        self._t0 = time.monotonic()
        self._matched = False
        self._toggled = False
        self._phase_logged = -1
        self._done_logged = False
        self.create_timer(1.0 / RATE, self._tick)
        self.get_logger().info(f"driving SONIC: start_delay={start_delay}s phases={phases}")

    def _send(self, vx, vy, wz, bh, mode, toggle=False):
        payload = {
            "navigate_cmd": [float(vx), float(vy), float(wz)],
            "base_height_command": float(bh),
            "locomotion_mode": int(mode),
        }
        if toggle:
            payload["toggle_policy_action"] = True
        packed = msgpack.packb(payload, use_bin_type=True)
        m = ByteMultiArray()
        m.data = [bytes([b]) for b in packed]  # rosidl requires each element be 1-byte bytes
        self._pub.publish(m)

    def _tick(self):
        # Hold the schedule until the binary's subscription is matched —
        # otherwise the single edge-triggered toggle can be published into the
        # void during DDS discovery (volatile durability: no replay).
        if not self._matched:
            if self._pub.get_subscription_count() == 0:
                self._t0 = time.monotonic()
                return
            self._matched = True
            print("subscriber matched — schedule starts now", flush=True)
        t = time.monotonic() - self._t0
        if t < self._start_delay:
            self._send(0, 0, 0, 0.78, 0)               # establish link, policy idle
            return
        if not self._toggled:
            self._send(0, 0, 0, 0.78, 0, toggle=True)  # ONE edge-trigger -> START policy
            self._toggled = True
            print(f"[{t:4.1f}s] >>> toggle_policy_action=True (START control)", flush=True)
            return
        tt = t - self._start_delay
        acc = 0.0
        for i, (vx, vy, wz, bh, mode, dur) in enumerate(self._phases):
            if tt <= acc + dur:
                self._send(vx, vy, wz, bh, mode)
                if self._phase_logged != i:
                    print(f"[{t:4.1f}s] phase {i}: navigate=({vx},{vy},{wz}) base_h={bh} mode={mode} for {dur}s", flush=True)
                    self._phase_logged = i
                return
            acc += dur
        if not self._done_logged:
            print("=== trajectory complete (holding stand) ===", flush=True)
            self._done_logged = True
        self._send(0, 0, 0, 0.78, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-delay", type=float, default=2.5,
                    help="SIM-seconds of idle NOOPs before the single policy toggle")
    ap.add_argument("--stand-secs", type=float, default=4.0,
                    help="stand duration (SIM-seconds) before and after the walk")
    ap.add_argument("--walk-secs", type=float, default=12.0, help="SIM-seconds")
    ap.add_argument("--vx", type=float, default=0.4)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--mode", type=int, default=2, help="locomotion_mode during the walk")
    ap.add_argument("--base-height", type=float, default=0.78)
    ap.add_argument("--rtf", type=float, default=1.0,
                    help="sim real-time factor this run uses. Durations above are "
                         "SIM-seconds; this script runs on the wall clock, so they "
                         "are divided by rtf — the trajectory then occupies the "
                         "same sim-time window at any rtf (band release, framing).")
    args = ap.parse_args()

    bh = args.base_height
    scale = 1.0 / args.rtf
    phases = [
        (0.0, 0.0, 0.0, bh, 0, args.stand_secs * scale),
        (args.vx, 0.0, args.wz, bh, args.mode, args.walk_secs * scale),
        (0.0, 0.0, 0.0, bh, 0, args.stand_secs * scale),
    ]

    rclpy.init()
    n = WBCDrive(phases, args.start_delay * scale)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
