"""Entry point: wires the high-level and low-level loops together.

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
import threading
import time

from agent.high_level.memory import Memory
from agent.high_level.planner import GeminiAgent
from agent.interaction.robot_interface import RobotInterface
from agent.interaction.state import State
from agent.low_level.executor import Action, ActionExecutor, RotateAction, StopAction, WalkAction
from agent.low_level.monitor import Monitor
from agent.harness.voice import RemoteVoiceListener, VoiceListener
from agent.logger import DashboardServer

logger = logging.getLogger(__name__)

_speak_thread: threading.Thread | None = None


def build_motion_action(motion: str) -> Action:
    """Map a motion string from the planner to an Action instance."""
    if motion == "walk":
        return WalkAction()
    elif motion == "rotate_left":
        return RotateAction(direction="left")
    elif motion == "rotate_right":
        return RotateAction(direction="right")
    elif motion == "stop":
        return StopAction()
    else:
        logger.warning("Unknown motion '%s', defaulting to stop", motion)
        return StopAction()


def speak_in_background(robot: RobotInterface, text: str, listener) -> None:
    """Fire-and-forget TTS without blocking the replan loop."""
    global _speak_thread
    if _speak_thread is not None and _speak_thread.is_alive():
        logger.debug("Skipping speech, previous utterance still playing")
        return

    def _do_speak():
        try:
            listener.mute(10.0)
            duration = robot.speak(text)
            if duration > 0:
                listener.mute(duration + 1.0)
        except Exception:
            logger.warning("Background speech failed", exc_info=True)

    _speak_thread = threading.Thread(target=_do_speak, daemon=True, name="speak-bg")
    _speak_thread.start()


def main() -> None:
    """Parse args, connect all subsystems, run the replan loop."""
    parser = argparse.ArgumentParser(description="G1 LLM Agent")
    parser.add_argument("--replan-time", type=float, default=2.0)
    parser.add_argument("--model", type=str, default="gemini-robotics-er-1.6-preview")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--dryrun", action="store_true")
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

    robot = RobotInterface(dryrun=args.dryrun, openai_api_key=openai_key)
    if args.dryrun:
        logger.info("[dryrun] Movement commands will be suppressed")
    robot.connect()
    logger.info("Robot connected")

    if args.mic_server:
        listener = RemoteVoiceListener(server_url=args.mic_server)
    else:
        listener = VoiceListener()
    listener.start()
    logger.info("Voice listener started")

    agent = GeminiAgent(gemini_api_key=gemini_key, model=args.model)
    agent.initialize()
    logger.info("Gemini agent initialized")

    dashboard = DashboardServer()
    dashboard.start()
    logger.info("Dashboard started at http://0.0.0.0:8080")

    executor = ActionExecutor(robot)
    action_duration = 15.0

    memory = Memory()
    state = State()

    shutdown_requested = False

    def handle_signal(sig, frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, handle_signal)

    input("\nAll systems ready. Unhook robot from harness, then press ENTER to start agent...")
    logger.info("Agent starting")

    try:
        logger.info("Agent running (replan every %.1fs, action duration %.1fs)",
                    args.replan_time, action_duration)

        while not shutdown_requested:
            cycle_start = time.monotonic()

            frame = robot.get_camera_frame()
            audio_bytes = listener.flush_audio()

            agent_context, agent_objective = memory.get()

            try:
                result = agent.get_action(
                    frame=frame,
                    audio_bytes=audio_bytes,
                    objective=agent_objective,
                    context=agent_context,
                    state_text=state.to_prompt_text(),
                )
            except Exception:
                logger.exception("Unexpected error in agent.get_action")
                result = {"motion": "stop", "speech": None, "memory": None, "objective": None}

            if result["objective"] and result["objective"].strip():
                new_objective = result["objective"][:500]
            else:
                new_objective = agent_objective

            memory.update(agent_context, new_objective)

            speech_preview = repr(result["speech"][:60]) if result["speech"] else "None"
            logger.info(
                "[agent] motion=%s | speech=%s | obj=%s",
                result["motion"], speech_preview, repr(new_objective[:60]),
            )

            dashboard.update_state(
                motion=result["motion"],
                objective=new_objective,
                memory=agent_context,
                speech=result.get("speech"),
            )

            motion_action = build_motion_action(result["motion"])
            executor.submit(motion_action, duration=action_duration)
            state.record_action(result["motion"], outcome="success")

            if result["speech"] and result["speech"].strip():
                speak_in_background(robot, result["speech"], listener)

            elapsed = time.monotonic() - cycle_start
            remaining = max(0, args.replan_time - elapsed)
            deadline = time.monotonic() + remaining
            while time.monotonic() < deadline and not shutdown_requested:
                time.sleep(0.1)

    except KeyboardInterrupt:
        pass

    logger.info("Stopping agent...")
    executor.stop()
    listener.stop()

    input("\nSecure robot in harness, then press ENTER to disconnect "
          "(WARNING: robot will collapse)...")
    robot.disconnect()
    logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
