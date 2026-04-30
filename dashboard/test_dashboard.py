"""Dry-run the dashboard server on port 8081 for visual inspection.

Usage (from repo root):
    python -m dashboard.test_dashboard

Opens the dashboard at http://localhost:8081 with fake state updates
so you can preview the UI and test the command center without ROS.
"""

import logging
import time

from dashboard.server import DashboardServer


def _on_command(cmd: str, text: str) -> None:
    print(f"[dashboard command] cmd={cmd!r}  text={text!r}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    port = 8081
    server = DashboardServer(
        dashboard_port=port,
        command_callback=_on_command,
    )
    server.set_agent_running(False)
    server.start()

    print(f"Dashboard dry-run at http://localhost:{port}")
    print("Press Ctrl+C to stop\n")

    motions = ["stop", "walk", "rotate_left", "rotate_right", "stop"]
    i = 0

    try:
        while True:
            motion = motions[i % len(motions)]
            server.update_state(
                motion=motion,
                objective=f"Demo objective (cycle {i})",
                speech="Hello from dry-run" if i % 3 == 0 else None,
            )
            i += 1
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nStopping.")
        server.stop()


if __name__ == "__main__":
    main()
