#!/usr/bin/env python3
"""Toggle keeper for SONIC engagement.

Streams NOOP ControlPolicy goals at 50Hz so the deploy binary's 1 sim-s
CONTROL_GOAL_TIMEOUT never trips during the WAIT->CONTROL transition, and
sends exactly ONE edge-triggered toggle_policy_action=True when the trigger
file appears (toggle is OR-accumulated binary-side; streaming it repeatedly
would toggle start->stop).

Files:
  /tmp/send_toggle  -> send the single toggle message (file is deleted after)
  /tmp/keeper_stop  -> exit cleanly
"""

import os
import time

import msgpack
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ByteMultiArray

SEND_TOGGLE = "/tmp/send_toggle"
KEEPER_STOP = "/tmp/keeper_stop"
RATE_HZ = 50.0


class ToggleKeeper(Node):

    def __init__(self):
        super().__init__("sonic_toggle_keeper")
        qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(
            ByteMultiArray, "ControlPolicy/upper_body_pose", qos)
        self._matched = False
        self._quiet_ticks = 0
        self.create_timer(1.0 / RATE_HZ, self._tick)

    def _tick(self):
        if os.path.exists(KEEPER_STOP):
            print("[keeper] stop file seen — exiting", flush=True)
            raise SystemExit(0)

        if not self._matched:
            if self._pub.get_subscription_count() == 0:
                return
            self._matched = True
            print("[keeper] subscriber matched — streaming NOOPs", flush=True)

        # The binary subscribes with QoS depth=1 and services the topic at
        # only ~5-10Hz (spin_some runs in its Input loop, slower in wall
        # time at rtf<1); a toggle followed by NOOPs gets overwritten
        # before it is read. Go quiet for 2s after the toggle so it
        # survives in the depth-1 history slot — a brief goal gap is fine
        # (verified: control engages from a single toggle on a quiet topic).
        if self._quiet_ticks > 0:
            self._quiet_ticks -= 1
            return

        toggle = False
        if os.path.exists(SEND_TOGGLE):
            os.remove(SEND_TOGGLE)
            toggle = True
            self._quiet_ticks = int(2.0 * RATE_HZ)
            print("[keeper] >>> toggle_policy_action=True sent (2s quiet)", flush=True)

        payload = {
            "navigate_cmd": [0.0, 0.0, 0.0],
            "base_height_command": 0.78,
            "locomotion_mode": 0,
        }
        if toggle:
            payload["toggle_policy_action"] = True
        packed = msgpack.packb(payload, use_bin_type=True)
        m = ByteMultiArray()
        m.data = [bytes([b]) for b in packed]
        self._pub.publish(m)


def main():
    rclpy.init()
    node = ToggleKeeper()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()
