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
import time

from agent.high_level.memory import Memory, MemoryIO
from agent.high_level.planner import HighLevelPlanner
from agent.interaction.robot_interface import RobotInterface
from agent.interaction.ros_bridge import RosBridge
from agent.low_level.executor import ActionExecutor
from agent.low_level.low_level_agent import LowLevelAgent
from agent.low_level.monitor import Monitor
from agent.harness.loop import AgentLoop
from agent.harness.voice import RemoteVoiceListener, TypedVoiceListener, VoiceListener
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
    parser.add_argument("--type-as-voice", action="store_true",
                        help="Type commands in terminal instead of using a microphone")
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

    shutdown_requested = False

    def handle_signal(sig, frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, handle_signal)

    # --- Connect subsystems ---
    robot = RobotInterface(dryrun=args.dryrun, openai_api_key=openai_key, controller=args.controller)
    try:
        robot.connect()
    except Exception:
        logger.exception("Failed to connect to robot")
        os._exit(1)
    logger.info("Robot connected (controller=%s%s)", args.controller, ", dryrun" if args.dryrun else "")

    if args.type_as_voice:
        listener = TypedVoiceListener()
    elif args.mic_server:
        listener = RemoteVoiceListener(server_url=args.mic_server)
    else:
        listener = VoiceListener()
    listener.start()
    logger.info("Voice listener started")

    planner = HighLevelPlanner(gemini_api_key=gemini_key, model=args.model)
    planner.initialize()
    logger.info("High-level planner initialized")

    low_level = LowLevelAgent(gemini_api_key=gemini_key, model=args.model)
    low_level.initialize()
    logger.info("Low-level agent initialized")

    ros_bridge = RosBridge()
    ros_bridge.start()
    logger.info("ROS bridge started")

    monitor = Monitor(ros_bridge)
    executor = ActionExecutor(robot, monitor)
    memory_io = MemoryIO(root="artifacts/memory")
    memory = Memory(io=memory_io)

    dashboard = DashboardServer(memory=memory)
    dashboard.start()
    logger.info("Dashboard started at http://0.0.0.0:8080")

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

    if shutdown_requested:
        robot.disconnect()
        return

    try:
        input("\nAll systems ready. Unhook robot from harness, then press ENTER to start agent...")
    except (KeyboardInterrupt, EOFError):
        robot.disconnect()
        return

    logger.info("Agent starting")
    shutdown_requested = False
    loop.run()

    while not shutdown_requested:
        time.sleep(0.1)

    logger.info("Stopping agent...")
    loop.stop()
    listener.stop()
    logger.info("Agent stopped — robot is standing")

    try:
        input("\nSecure robot in harness, then press ENTER to disconnect "
              "(WARNING: robot will collapse)...")
    except (KeyboardInterrupt, EOFError):
        pass

    robot.disconnect()
    logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
