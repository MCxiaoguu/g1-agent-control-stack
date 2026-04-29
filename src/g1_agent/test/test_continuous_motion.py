"""Test that repeated same-motion submissions produce continuous movement.

Run:
    python -m g1_agent.test.test_continuous_motion
"""

import threading
import time

from g1_agent.low_level.executor import ActionExecutor, ActionHandle
from g1_agent.low_level.monitor import ActionStatus, Monitor


def run_test():
    calls: list[tuple[float, str]] = []
    call_lock = threading.Lock()

    def mock_service_call(action: str, params_json: str) -> tuple[bool, str]:
        with call_lock:
            calls.append((time.monotonic(), action))
        return (True, "")

    monitor = Monitor()
    executor = ActionExecutor(service_call_fn=mock_service_call, monitor=monitor)

    print("=== Test: repeated 'walk' submissions ===")
    print(f"    submitting 'walk' every 0.1s for 1s")
    print()

    start = time.monotonic()

    for i in range(10):
        executor.submit_motion("walk")
        was_skipped = monitor.get_active_motion() == "walk" and i > 0
        elapsed = time.monotonic() - start
        print(f"  t={elapsed:.2f}s  submit 'walk' -> {'SKIPPED (same motion)' if was_skipped else 'NEW action'}")
        time.sleep(0.1)

    time.sleep(0.5)

    with call_lock:
        walk_calls = [(t, a) for t, a in calls if a == "walk"]

    if not walk_calls:
        print("\n  FAIL: no walk commands received at all!")
        return

    first_walk = walk_calls[0][0] - start
    last_walk = walk_calls[-1][0] - start
    walk_span = last_walk - first_walk

    gaps = []
    for i in range(1, len(walk_calls)):
        dt = walk_calls[i][0] - walk_calls[i - 1][0]
        if dt > 0.15:
            gaps.append((walk_calls[i - 1][0] - start, dt))

    print()
    print(f"  Total walk calls:     {len(walk_calls)}")
    print(f"  Walk active from:     t={first_walk:.2f}s to t={last_walk:.2f}s  (span={walk_span:.2f}s)")
    print(f"  Gaps > 150ms:         {len(gaps)}")
    for gap_at, dt in gaps:
        print(f"    gap at t={gap_at:.2f}s, duration={dt*1000:.0f}ms")
    print()

    if walk_span < 0.8:
        print(f"  FAIL: robot only walked for {walk_span:.2f}s, expected ~1.0s continuous")
    elif gaps:
        print(f"  FAIL: {len(gaps)} gap(s) detected — motion was interrupted")
    else:
        print(f"  PASS: continuous motion for {walk_span:.2f}s with no gaps")


if __name__ == "__main__":
    run_test()
