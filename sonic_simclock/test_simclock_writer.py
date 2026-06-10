#!/usr/bin/env python3
"""Synthetic shm writer for test_simclock.cpp: advances sim time at --rate x wall,
updating the page at --hz (default 66), emulating the /clock-fed daemon."""
import argparse
import mmap
import os
import struct
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shm", default="/dev/shm/test_sim_clock")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--hz", type=float, default=66.0)
    ap.add_argument("--secs", type=float, default=10.0)
    args = ap.parse_args()

    fd = os.open(args.shm, os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(fd, 64)
    mm = mmap.mmap(fd, 64)
    os.close(fd)

    seq = 0
    t0 = time.monotonic_ns()
    end = t0 + int(args.secs * 1e9)
    while time.monotonic_ns() < end:
        mono = time.monotonic_ns()
        sim = int((mono - t0) * args.rate)
        seq += 1
        mm[0:8] = struct.pack("<Q", seq)
        mm[8:32] = struct.pack("<QQd", sim, mono, args.rate)
        seq += 1
        mm[0:8] = struct.pack("<Q", seq)
        time.sleep(1.0 / args.hz)


if __name__ == "__main__":
    main()
