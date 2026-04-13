#!/usr/bin/env python3
"""G1 Agent: LLM-controlled humanoid robot.

Usage:
    python run_agent.py [--replan-time 2.0] [--model gemini-3.1-flash-lite-preview]

Environment variables:
    OPENAI_API_KEY   - For Whisper transcription
    GEMINI_API_KEY   - For Gemini agent
"""

import argparse
import logging
import os
import signal
import sys
import time

from actions import (
    Action,
    ActionExecutor,
    RotateAction,
    SpeakAction,
    StopAction,
    WalkAction,
)
from agent import GeminiAgent
from robot_interface import RobotInterface
from voice import VoiceListener

logger = logging.getLogger(__name__)


def build_action(tool_name: str, tool_args: dict, voice_listener: VoiceListener) -> Action:
    """Map a Gemini tool call to an Action instance."""
    if tool_name == "walk":
        return WalkAction()
    elif tool_name == "rotate":
        return RotateAction(direction=tool_args.get("direction", "left"))
    elif tool_name == "speak":
        return SpeakAction(text=tool_args.get("text", ""), voice_listener=voice_listener)
    elif tool_name == "stop":
        return StopAction()
    else:
        logger.warning("Unknown tool '%s', defaulting to stop", tool_name)
        return StopAction()


def main():
    parser = argparse.ArgumentParser(description="G1 LLM Agent")
    parser.add_argument(
        "--replan-time", type=float, default=2.0,
        help="Seconds between replan cycles (default: 2.0)",
    )
    parser.add_argument(
        "--model", type=str, default="gemini-3.1-flash-lite-preview",
        help="Gemini model name (default: gemini-3.1-flash-lite-preview)",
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
        listener = VoiceListener(openai_api_key=openai_key)
    listener.start()
    logger.info("Voice listener started")

    # --- Phase 3: Initialize Gemini agent ---
    agent = GeminiAgent(gemini_api_key=gemini_key, model=args.model)
    agent.initialize()
    logger.info("Gemini agent initialized")

    # --- Phase 4: Create action executor ---
    executor = ActionExecutor(robot)
    # Action duration must outlast the Gemini API call (~5s) so the current action
    # keeps running until the next decision arrives. It's always cancelled early by
    # the next submit(), so this is just a safety timeout.
    action_duration = 15.0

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

            # Check for "terminate" voice command
            if listener.terminate_requested:
                logger.info("[agent] Terminate voice command received")
                break

            # Gather observations
            frame = robot.get_camera_frame()
            transcript = listener.flush_transcript()

            # Query Gemini for next action
            try:
                tool_name, tool_args, scene = agent.get_action(frame, transcript)
                action_str = tool_name if not tool_args else f"{tool_name}({tool_args})"
                if scene:
                    logger.info('[agent] Saw "%s", took action %s', scene, action_str)
                else:
                    logger.info("[agent] Took action %s", action_str)
            except Exception:
                logger.exception("Unexpected error in agent.get_action")
                tool_name, tool_args = "stop", {}

            # Execute the action
            action = build_action(tool_name, tool_args, listener)
            executor.submit(action, duration=action_duration)

            # Sleep until next replan (in small increments for responsiveness)
            elapsed = time.monotonic() - cycle_start
            remaining = max(0, args.replan_time - elapsed)
            deadline = time.monotonic() + remaining
            while time.monotonic() < deadline and not shutdown_requested and not listener.terminate_requested:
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
