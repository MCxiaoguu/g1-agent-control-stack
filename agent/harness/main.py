"""Entry point: connect all subsystems and hand off to the replan loop.

Usage:
    python -m agent.harness.main [--replan-time 2.0] [--model gemini-robotics-er-1.6-preview]

Environment variables:
    OPENAI_API_KEY   - For TTS
    GEMINI_API_KEY   - For Gemini agent
"""

import argparse
import logging
import os
import signal
import sys

from agent.high_level.memory import Memory, MemoryIO
from agent.high_level.planner import HighLevelPlanner
from agent.interaction.robot_interface import RobotInterface
from agent.interaction.ros_bridge import RosBridge
from agent.low_level.executor import ActionExecutor
from agent.low_level.low_level_agent import LowLevelAgent
from agent.low_level.monitor import Monitor
from agent.harness.loop import AgentLoop
from agent.harness.voice import RemoteVoiceListener, VoiceListener
from agent.logger import DashboardServer

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="G1 LLM Agent")
    parser.add_argument("--replan-time", type=float, default=2.0)
    parser.add_argument("--model", type=str, default="gemini-robotics-er-1.6-preview")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("--controller", type=str, default="sdk", choices=["sdk", "groot"])
    parser.add_argument("--mic-server", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        force=True,
    )
    for name in ["httpx", "openai", "google", "urllib3", "cyclonedds",
                 "lerobot", "unitree_sdk2py", "httpcore"]:
        logging.getLogger(name).setLevel(logging.WARNING)

    openai_key = os.environ.get("OPENAI_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not openai_key:
        sys.exit("Error: OPENAI_API_KEY environment variable not set")
    if not gemini_key:
        sys.exit("Error: GEMINI_API_KEY environment variable not set")

    # Early signal handler so Ctrl+C always works, even during setup
    def early_exit(sig, frame):
        logger.info("Ctrl+C during setup, exiting")
        sys.exit(1)
    signal.signal(signal.SIGINT, early_exit)

    # --- Connect subsystems ---
    robot = RobotInterface(dryrun=args.dryrun, openai_api_key=openai_key, controller=args.controller)
    robot.connect()
    logger.info("Robot connected (controller=%s%s)", args.controller, ", dryrun" if args.dryrun else "")

    listener = RemoteVoiceListener(server_url=args.mic_server) if args.mic_server else VoiceListener()
    listener.start()
    logger.info("Voice listener started")

    planner = HighLevelPlanner(gemini_api_key=gemini_key, model=args.model)
    planner.initialize()
    logger.info("High-level planner initialized")

    low_level = LowLevelAgent(gemini_api_key=gemini_key, model=args.model)
    low_level.initialize()
    logger.info("Low-level agent initialized")

    dashboard = DashboardServer()
    dashboard.start()
    logger.info("Dashboard started at http://0.0.0.0:8080")

    ros_bridge = RosBridge()
    ros_bridge.start()
    logger.info("ROS bridge started")

    monitor = Monitor(ros_bridge)
    executor = ActionExecutor(robot, monitor)
    memory_io = MemoryIO(root="artifacts/memory")
    memory = Memory(io=memory_io)

    loop = AgentLoop(
        planner=planner,
        low_level=low_level,
        executor=executor,
        robot=robot,
        listener=listener,
        memory=memory,
        ros_bridge=ros_bridge,
        dashboard=dashboard,
        replan_interval=args.replan_time,
    )

    stopped = False

    def handle_signal(sig, frame):
        nonlocal stopped
        if not stopped:
            logger.info("Ctrl+C: stopping agent (robot will stand). Press Ctrl+C again to disconnect.")
            loop.stop()
            stopped = True
        else:
            logger.info("Ctrl+C: disconnecting (robot will collapse)")
            robot.disconnect()
            sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)

    input("\nAll systems ready. Unhook robot from harness, then press ENTER to start agent...")
    logger.info("Agent starting")

    loop.run()

    logger.info("Agent stopped — robot is standing")
    input("\nSecure robot in harness, then press ENTER to disconnect "
          "(WARNING: robot will collapse)...")
    robot.disconnect()
    logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
