#!/usr/bin/env python3
"""Sidecar that feeds the SONIC sim clock from the simulator's ROS2 /clock.

Writes a 64-byte seqlock page (see sim_clock.hpp ShmPage) into a shared
memory file. The patched g1_deploy binary (run with SIM_CLOCK_SHM pointing
at the same file) reads it on every simclock::now() call:

    struct ShmPage {            # little-endian, 64 bytes
        uint64 seq              # even = stable, odd = write in flight
        uint64 sim_ns           # sim time at last /clock message
        uint64 mono_ns          # CLOCK_MONOTONIC at receipt of that message
        double rate             # filtered d(sim)/d(wall)
        pad to 64
    }

The page is seeded with (sim=0, rate=1.0) so a binary started before the
simulator still ticks at real rate from t=0; the first /clock message jumps
simulated time forward (the reader clamps monotonically, never backwards).

Rate filter hardening: RELIABLE-QoS /clock messages can be delivered in
bursts after an executor stall, giving adjacent pairs with tiny wall
spacing and huge instantaneous rates. Pairs with wall spacing under 25% of
the typical interval are used only to re-anchor (sim_ns, mono_ns) — they do
not update the rate — and the instantaneous rate is clamped to [0.5x, 2x]
of the current estimate before the EMA.

Atomicity note: the seqlock protocol relies on 8-byte-aligned plain stores
being atomic and program-ordered, which holds on x86-64 (TSO). On aarch64
the writer would need release-ordered stores (ctypes/C helper).

Run inside the agent container (same /dev/shm as the binary):
    python3 simclock_daemon.py --shm /dev/shm/sonic_sim_clock
"""

from __future__ import annotations

import argparse
import mmap
import os
import platform
import struct
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

PAGE_SIZE = 64
WARMUP_MSGS = 20
WARMUP_ALPHA = 0.3


class ShmWriter:
    def __init__(self, path: str):
        # Create the seeded page atomically (temp + rename) so a reader can
        # never mmap a zero-length file (SIGBUS on first access).
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(struct.pack("<QQQd", 0, 0, time.monotonic_ns(), 1.0)
                    + b"\0" * (PAGE_SIZE - 32))
        os.rename(tmp, path)
        fd = os.open(path, os.O_RDWR)
        self._mm = mmap.mmap(fd, PAGE_SIZE)
        os.close(fd)
        self._seq = 0

    def write(self, sim_ns: int, mono_ns: int, rate: float):
        # Seqlock: bump to odd, write payload, bump to even. A single-word
        # store is atomic on x86-64; the C++ reader retries on odd/changed.
        self._seq += 1
        self._mm[0:8] = struct.pack("<Q", self._seq)
        self._mm[8:32] = struct.pack("<QQd", sim_ns, mono_ns, rate)
        self._seq += 1
        self._mm[0:8] = struct.pack("<Q", self._seq)


class SimClockDaemon(Node):
    def __init__(self, shm_path: str, alpha: float, rate_floor: float, rate_ceil: float):
        super().__init__("sonic_simclock_daemon")
        if platform.machine() != "x86_64":
            self.get_logger().warning(
                f"arch {platform.machine()}: plain-store seqlock writes are only "
                "ordered on x86-64 — see module docstring before trusting this")
        self._shm = ShmWriter(shm_path)
        self._alpha = alpha
        self._rate_floor = rate_floor
        self._rate_ceil = rate_ceil
        self._rate = 1.0
        self._prev_sim = None
        self._prev_mono = None
        self._dmono_ema = None
        self._msg_count = 0
        self._last_report = time.monotonic()

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Clock, "/clock", self._on_clock, qos)
        self.get_logger().info(
            f"feeding {shm_path} from /clock (alpha={alpha}, ceil={rate_ceil}x)")

    def _on_clock(self, msg: Clock):
        mono = time.monotonic_ns()
        sim = msg.clock.sec * 1_000_000_000 + msg.clock.nanosec

        if self._prev_sim is not None:
            dsim = sim - self._prev_sim
            dmono = mono - self._prev_mono
            if dsim < 0:
                # The reader's monotonic clamp will hold its clock flat until
                # the restarted sim re-reaches the old value — i.e. forever.
                self.get_logger().error(
                    "sim time went BACKWARDS (sim restart?) — the deploy binary's "
                    "clock is now frozen; RESTART the binary (and this daemon)")
                self._rate = 1.0
                self._dmono_ema = None
                self._prev_sim, self._prev_mono = sim, mono
                return
            # Burst-delivery guard: queued RELIABLE messages arrive back-to-back
            # with tiny dmono and absurd dsim/dmono. Use them to re-anchor the
            # page (below) but never to update the rate.
            if self._dmono_ema is None or dmono >= 0.25 * self._dmono_ema:
                if dmono > 0:
                    inst = dsim / dmono
                    inst = min(max(inst, 0.5 * self._rate), 2.0 * self._rate)
                    inst = min(max(inst, self._rate_floor), self._rate_ceil)
                    a = WARMUP_ALPHA if self._msg_count < WARMUP_MSGS else self._alpha
                    self._rate += a * (inst - self._rate)
                    self._dmono_ema = (dmono if self._dmono_ema is None
                                       else self._dmono_ema + 0.1 * (dmono - self._dmono_ema))

        self._prev_sim, self._prev_mono = sim, mono
        self._shm.write(sim, mono, self._rate)

        self._msg_count += 1
        now = time.monotonic()
        if now - self._last_report >= 5.0:
            self.get_logger().info(
                f"sim_t={sim / 1e9:.2f}s rate={self._rate:.3f}x msgs={self._msg_count}")
            self._last_report = now


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shm", default="/dev/shm/sonic_sim_clock")
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="EMA coefficient for the rate estimate (per /clock msg)")
    ap.add_argument("--rate-floor", type=float, default=0.01)
    ap.add_argument("--rate-ceil", type=float, default=4.0,
                    help="max believable sim rate; keep ~2x the highest planned rtf")
    args = ap.parse_args()

    rclpy.init()
    node = SimClockDaemon(args.shm, args.alpha, args.rate_floor, args.rate_ceil)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
