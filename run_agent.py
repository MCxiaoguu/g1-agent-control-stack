#!/usr/bin/env python3
"""G1 Agent: LLM-controlled humanoid robot.

Usage:
    python run_agent.py [--replan-time 2.0] [--model gemini-robotics-er-1.6-preview]

Environment variables:
    OPENAI_API_KEY   - For TTS (text-to-speech)
    GEMINI_API_KEY   - For Gemini agent
"""

import argparse
import logging
import os
import signal
import sys
import threading
import time

from actions import (
    Action,
    ActionExecutor,
    RotateAction,
    StopAction,
    WalkAction,
)
from agent import GeminiAgent
from logger import DashboardServer
from robot_interface import RobotInterface
from voice import VoiceListener

logger = logging.getLogger(__name__)

_speak_thread: threading.Thread | None = None


def build_motion_action(motion: str) -> Action:
    """Map a motion string from the act() tool to an Action instance."""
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
    """Fire-and-forget TTS in a background thread. Skips if already speaking."""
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


def main():
    parser = argparse.ArgumentParser(description="G1 LLM Agent")
    parser.add_argument(
        "--replan-time", type=float, default=2.0,
        help="Seconds between replan cycles (default: 2.0)",
    )
    parser.add_argument(
        "--model", type=str, default="gemini-robotics-er-1.6-preview",
        help="Gemini model name (default: gemini-robotics-er-1.6-preview)",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--dryrun", action="store_true",
        help="Run full pipeline but block movement commands from reaching the robot",
    )
    parser.add_argument(
        "--mic-server", type=str, default=None,
        help="URL of remote mic server (e.g. http://<mac-tailscale-ip>:8089)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        force=True,
    )
    # Suppress noisy loggers — only show __main__ and voice/agent/actions
    for name in ["httpx", "openai", "google", "urllib3", "cyclonedds",
                  "lerobot", "unitree_sdk2py", "httpcore"]:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Validate environment variables
    openai_key = os.environ.get("OPENAI_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not openai_key:
        sys.exit("Error: OPENAI_API_KEY environment variable not set")
    if not gemini_key:
        sys.exit("Error: GEMINI_API_KEY environment variable not set")

    # --- Phase 1: Connect to robot ---
    robot = RobotInterface(dryrun=args.dryrun, openai_api_key=openai_key)
    if args.dryrun:
        logger.info("[dryrun] Movement commands will be suppressed")
    robot.connect()
    logger.info("Robot connected")

    # --- Phase 2: Start voice listener ---
    if args.mic_server:
        from voice import RemoteVoiceListener
        listener = RemoteVoiceListener(server_url=args.mic_server)
    else:
        listener = VoiceListener()
    listener.start()
    logger.info("Voice listener started")

    # --- Phase 3: Initialize Gemini agent ---
    agent = GeminiAgent(gemini_api_key=gemini_key, model=args.model)
    agent.initialize()
    logger.info("Gemini agent initialized")

    # --- Phase 4: Start live dashboard ---
    dashboard = DashboardServer()
    dashboard.start()
    logger.info("Dashboard started at http://0.0.0.0:8080")

    # --- Phase 5: Create action executor ---
    executor = ActionExecutor(robot)
    action_duration = 15.0

    # Agent state — persistent across cycles
    agent_objective = "Await instruction"
    agent_memory = ""

    # Graceful shutdown on SIGINT
    shutdown_requested = False

    def handle_signal(sig, frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, handle_signal)

    # Wait for user to unhook robot from harness
    input("\nAll systems ready. Unhook robot from harness, then press ENTER to start agent...")
    logger.info("Agent starting")

    # --- Main replan loop ---
    try:
        logger.info("Agent running (replan every %.1fs, action duration %.1fs)",
                     args.replan_time, action_duration)

        while not shutdown_requested:
            cycle_start = time.monotonic()

            # Gather observations
            frame = robot.get_camera_frame()
            audio_bytes = listener.flush_audio()

            # Query Gemini for next action
            try:
                result = agent.get_action(frame, audio_bytes, agent_objective, agent_memory)
            except Exception:
                logger.exception("Unexpected error in agent.get_action")
                result = {"motion": "stop", "speech": None, "memory": None, "objective": None}

            # Update persistent state (empty strings treated as no-update)
            if result["memory"] and result["memory"].strip():
                agent_memory = result["memory"][:2000]
            if result["objective"] and result["objective"].strip():
                agent_objective = result["objective"][:500]

            # Log the cycle
            speech_preview = repr(result["speech"][:60]) if result["speech"] else "None"
            logger.info(
                "[agent] motion=%s | speech=%s | obj=%s | mem=%d chars",
                result["motion"], speech_preview,
                repr(agent_objective[:60]), len(agent_memory),
            )

            # Push state to dashboard
            dashboard.update_state(
                motion=result["motion"],
                objective=agent_objective,
                memory=agent_memory,
                speech=result.get("speech"),
            )

            # Dispatch motion
            motion_action = build_motion_action(result["motion"])
            executor.submit(motion_action, duration=action_duration)

            # Dispatch speech concurrently
            if result["speech"] and result["speech"].strip():
                speak_in_background(robot, result["speech"], listener)

            # Sleep until next replan (in small increments for responsiveness)
            elapsed = time.monotonic() - cycle_start
            remaining = max(0, args.replan_time - elapsed)
            deadline = time.monotonic() + remaining
            while time.monotonic() < deadline and not shutdown_requested:
                time.sleep(0.1)

    except KeyboardInterrupt:
        pass

    # Stop agent logic but keep the robot standing
    logger.info("Stopping agent...")
    executor.stop()
    listener.stop()

    # Wait for user to secure robot before killing the balance policy
    input("\nSecure robot in harness, then press ENTER to disconnect "
          "(WARNING: robot will collapse)...")
    robot.disconnect()
    logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
