"""Test that repeated same-motion submissions produce continuous movement.

Run:
    conda run -n g1-agent --cwd /home/engram/workareas/agent_design \
        python -m agent.test.test_continuous_motion
"""

import threading
import time

from agent.low_level.executor import ActionExecutor, ActionHandle
from agent.low_level.monitor import ActionStatus, Monitor


class FakeRosBridge:
    def get_robot_state(self):
        return None


class FakeRobot:
    def __init__(self):
        self.commands: list[tuple[float, tuple]] = []
        self._lock = threading.Lock()

    def send_locomotion_command(self, lx, ly, rx, ry):
        with self._lock:
            self.commands.append((time.monotonic(), (lx, ly, rx, ry)))

    def execute_gesture(self, name):
        pass


def run_test():
    bridge = FakeRosBridge()
    monitor = Monitor(bridge)
    robot = FakeRobot()
    executor = ActionExecutor(robot, monitor)

    print("=== Test: repeated 'walk' submissions ===")
    print(f"    submitting 'walk' every 0.1s for 1s")
    print()

    start = time.monotonic()
    handles = []

    # Simulate the low-level tick: submit "walk" every 0.1s
    for i in range(10):
        h = executor.submit_motion("walk")
        was_skipped = monitor.get_active_motion() == "walk" and len(handles) > 0
        elapsed = time.monotonic() - start
        print(f"  t={elapsed:.2f}s  submit 'walk' -> {'SKIPPED (same motion)' if was_skipped else 'NEW action'}")
        handles.append(h)
        time.sleep(0.1)

    # Wait for everything to settle
    time.sleep(0.5)
    total_time = time.monotonic() - start

    # Analyze the locomotion commands
    with robot._lock:
        cmds = list(robot.commands)

    if not cmds:
        print("\n  FAIL: no locomotion commands received at all!")
        return

    # Check for gaps: any period > 0.15s with no command sent?
    gaps = []
    for i in range(1, len(cmds)):
        dt = cmds[i][0] - cmds[i - 1][0]
        if dt > 0.15:
            gap_at = cmds[i - 1][0] - start
            gaps.append((gap_at, dt))

    # Check how long the robot was actually moving (non-zero ly)
    walk_cmds = [(t, c) for t, c in cmds if c[1] != 0.0]
    stop_cmds = [(t, c) for t, c in cmds if c == (0.0, 0.0, 0.0, 0.0)]

    first_walk = walk_cmds[0][0] - start if walk_cmds else None
    last_walk = walk_cmds[-1][0] - start if walk_cmds else None
    walk_span = last_walk - first_walk if walk_cmds else 0

    print()
    print(f"  Total commands sent:  {len(cmds)}")
    print(f"  Walk commands:        {len(walk_cmds)}")
    print(f"  Stop commands:        {len(stop_cmds)}")
    print(f"  Walk active from:     t={first_walk:.2f}s to t={last_walk:.2f}s  (span={walk_span:.2f}s)")
    print(f"  Gaps > 150ms:         {len(gaps)}")
    for gap_at, dt in gaps:
        print(f"    gap at t={gap_at:.2f}s, duration={dt*1000:.0f}ms")
    print()

    if walk_span < 0.8:
        print(f"  FAIL: robot only walked for {walk_span:.2f}s, expected ~1.0s continuous")
        print(f"        (action likely expired and was not extended)")
    elif gaps:
        print(f"  FAIL: {len(gaps)} gap(s) detected — motion was interrupted")
    else:
        print(f"  PASS: continuous motion for {walk_span:.2f}s with no gaps")


if __name__ == "__main__":
    run_test()
