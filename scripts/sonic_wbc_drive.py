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
import json
import time

import msgpack
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ByteMultiArray

RATE = 50.0

# locomotion_mode: 0 idle, 1 slow, 2 walk, 3 run, 4 squat, 6 kneel (SONIC planner modes)


def _yaw_deg(q) -> float:
    import math
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y),
                                    1 - 2 * (q.y * q.y + q.z * q.z)))


def _ang_diff(a: float, b: float) -> float:
    """Smallest signed difference a-b in degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


class SquareClosedLoop(Node):
    """Walk a closed square using ground-truth odometry feedback.

    SONIC's navigate_cmd is gamepad-style: wz integrates a facing target whose
    realized turn rate varies run to run, and the movement direction snaps to
    45-degree bins. Open-loop turn timing therefore cannot reliably close a
    square. Here each 90-degree turn runs until the MEASURED yaw reaches its
    target, and each side runs until the corner coordinate is reached — so
    errors self-correct and the path returns to the start.
    """

    LEAD_DEG = 18.0     # stop commanding wz this early; facing target leads the body
    SETTLE_S = 2.0      # sim-seconds to settle after each turn/side
    STOP_LEAD_M = 0.12  # stop walking this early; the gait takes ~2 steps to stop

    def __init__(self, args):
        super().__init__("sonic_square_drive")
        from nav_msgs.msg import Odometry
        qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(ByteMultiArray, "ControlPolicy/upper_body_pose", qos)
        self.create_subscription(Odometry, "/sim/ground_truth_odom", self._on_odom, 10)
        self._a = args
        self._scale = 1.0 / args.rtf  # wall-secs per sim-sec
        self._pose = None             # (x, y, yaw_deg)
        self._origin = None
        self._matched = False
        self._toggled = False
        self._state = "WAIT"
        self._leg = 0                 # 0..3 sides done
        self._t_state = time.monotonic()
        self.create_timer(1.0 / RATE, self._tick)
        self.get_logger().info(
            f"closed-loop square: side={args.side_len}m vx={args.vx} turn_wz={args.turn_wz}")

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        self._pose = (p.x, p.y, _yaw_deg(msg.pose.pose.orientation))

    def _send(self, vx, wz, mode, toggle=False):
        payload = {
            "navigate_cmd": [float(vx), 0.0, float(wz)],
            "base_height_command": float(self._a.base_height),
            "locomotion_mode": int(mode),
        }
        if toggle:
            payload["toggle_policy_action"] = True
        packed = msgpack.packb(payload, use_bin_type=True)
        m = ByteMultiArray()
        m.data = [bytes([b]) for b in packed]
        self._pub.publish(m)

    def _enter(self, state):
        x, y, yaw = self._pose if self._pose else (0, 0, 0)
        print(f"[square] -> {state} (leg {self._leg}) at ({x:+.2f},{y:+.2f}) yaw={yaw:+.0f}",
              flush=True)
        self._state = state
        self._t_state = time.monotonic()

    def _elapsed_sim(self):
        return (time.monotonic() - self._t_state) / self._scale

    def _tick(self):
        if not self._matched:
            if self._pub.get_subscription_count() == 0:
                return
            self._matched = True
            self._enter("WAIT")
        if self._pose is None:
            return
        a, (x, y, yaw) = self._a, self._pose

        if self._state == "WAIT":
            self._send(0, 0, 0)
            if self._elapsed_sim() >= a.start_delay:
                self._send(0, 0, 0, toggle=True)
                print("[square] >>> toggle_policy_action=True", flush=True)
                self._enter("STAND")
        elif self._state == "STAND":
            self._send(0, 0, 0)
            if self._elapsed_sim() >= a.stand_secs:
                self._origin = (x, y)
                self._enter("SIDE")
        elif self._state == "SIDE":
            self._send(a.vx, 0, a.mode)
            ox, oy = self._origin
            L = a.side_len - self.STOP_LEAD_M
            done = [x - ox >= L, y - oy >= L, x - ox <= self.STOP_LEAD_M,
                    y - oy <= self.STOP_LEAD_M][self._leg]
            if done or self._elapsed_sim() > 25:
                self._leg += 1
                self._enter("SETTLE")
        elif self._state == "SETTLE":
            self._send(0, 0, a.mode)
            if self._elapsed_sim() >= self.SETTLE_S:
                self._enter("DONE" if self._leg >= 4 else "TURN")
        elif self._state == "TURN":
            target = (90.0 * self._leg) % 360.0
            err = _ang_diff(target, yaw)
            if abs(err) <= self.LEAD_DEG or self._elapsed_sim() > 20:
                self._enter("TURN_SETTLE")
                self._send(0, 0, a.turn_mode)
            else:
                self._send(0, a.turn_wz if err > 0 else -a.turn_wz, a.turn_mode)
        elif self._state == "TURN_SETTLE":
            self._send(0, 0, a.turn_mode)
            if self._elapsed_sim() >= self.SETTLE_S:
                target = (90.0 * self._leg) % 360.0
                if abs(_ang_diff(target, yaw)) > 25.0:
                    self._enter("TURN")  # trim pulse
                else:
                    self._enter("SIDE")
        elif self._state == "DONE":
            self._send(0, 0, 0)
            if self._elapsed_sim() < 0.1:
                ox, oy = self._origin
                print(f"[square] trajectory complete — closure error "
                      f"{((x-ox)**2 + (y-oy)**2) ** 0.5:.2f}m at ({x:+.2f},{y:+.2f})",
                      flush=True)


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
    ap.add_argument("--square", action="store_true",
                    help="walk a closed square: 4x [side, 90deg left turn in place]")
    ap.add_argument("--square-closed", action="store_true",
                    help="closed-loop square using /sim/ground_truth_odom feedback")
    ap.add_argument("--side-len", type=float, default=1.6, help="square side length (m)")
    ap.add_argument("--side-secs", type=float, default=9.0, help="SIM-seconds per square side")
    ap.add_argument("--turn-secs", type=float, default=5.2, help="SIM-seconds per corner turn")
    ap.add_argument("--turn-wz", type=float, default=0.3, help="rad/s yaw rate during turns")
    ap.add_argument("--turn-vx", type=float, default=0.0,
                    help="forward speed during turns (0 = facing turn in place)")
    ap.add_argument("--turn-mode", type=int, default=1,
                    help="locomotion_mode during turns (1=slow gait often steadier)")
    ap.add_argument("--turn-bursts", type=int, default=1,
                    help="split each 90deg turn into N bursts with settle pauses")
    ap.add_argument("--pause-secs", type=float, default=1.0,
                    help="step-in-place pause between square segments (settles gait)")
    ap.add_argument("--phases", type=str, default=None,
                    help="JSON [[vx,vy,wz,base_height,mode,sim_secs],...] — custom "
                         "trajectory overriding the built-in stand/walk/stand "
                         "(e.g. carry demos with squat phases via base_height)")
    ap.add_argument("--rtf", type=float, default=1.0,
                    help="sim real-time factor this run uses. Durations above are "
                         "SIM-seconds; this script runs on the wall clock, so they "
                         "are divided by rtf — the trajectory then occupies the "
                         "same sim-time window at any rtf (band release, framing).")
    args = ap.parse_args()

    if args.square_closed:
        rclpy.init()
        n = SquareClosedLoop(args)
        try:
            rclpy.spin(n)
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            n.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        return

    bh = args.base_height
    scale = 1.0 / args.rtf
    if args.phases:
        phases = [(float(vx), float(vy), float(wz), float(p_bh), int(mode), float(dur) * scale)
                  for vx, vy, wz, p_bh, mode, dur in json.loads(args.phases)]
    elif args.square:
        pause = (0.0, 0.0, 0.0, bh, args.mode, args.pause_secs * scale)
        burst_secs = args.turn_secs / args.turn_bursts
        phases = [(0.0, 0.0, 0.0, bh, 0, args.stand_secs * scale)]
        for _ in range(4):
            phases.append((args.vx, 0.0, 0.0, bh, args.mode, args.side_secs * scale))
            phases.append(pause)
            for _ in range(args.turn_bursts):
                phases.append((args.turn_vx, 0.0, args.turn_wz, bh, args.turn_mode,
                               burst_secs * scale))
                phases.append(pause)
        phases.append((0.0, 0.0, 0.0, bh, 0, args.stand_secs * scale))
    else:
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
