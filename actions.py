import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_interface import RobotInterface

logger = logging.getLogger(__name__)


class Action(ABC):
    """Base class for robot actions.

    Subclasses implement execute() and cleanup(). The executor runs execute()
    in a background thread and calls cleanup() when it finishes.

    To add a new action:
      1. Subclass Action, implement execute() and cleanup()
      2. Add a tool declaration in agent.py TOOL_DECLARATIONS
      3. Add a case to build_action() in run_agent.py
    """

    @abstractmethod
    def execute(self, robot: "RobotInterface", cancel_event: threading.Event, duration: float) -> None:
        """Run the action for up to `duration` seconds.

        Must check cancel_event frequently (~50ms) and return early if set.
        """
        ...

    @abstractmethod
    def cleanup(self, robot: "RobotInterface", was_cancelled: bool) -> None:
        """Called after execute() returns.

        If was_cancelled is True (superseded by new action), do NOT send stop —
        the next action takes over immediately for seamless transitions.
        If was_cancelled is False (natural timeout), send stop for safety.
        """
        ...


class WalkAction(Action):
    """Walk forward at a steady pace."""

    def __init__(self, speed: float = 0.3):
        self._speed = speed

    def execute(self, robot, cancel_event, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not cancel_event.is_set():
            robot.send_locomotion_command(lx=0.0, ly=self._speed, rx=0.0, ry=0.0)
            time.sleep(0.05)

    def cleanup(self, robot, was_cancelled):
        if not was_cancelled:
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)


class RotateAction(Action):
    """Rotate in place. 'left' or 'right'."""

    def __init__(self, direction: str, speed: float = 0.4):
        # Positive rx -> clockwise (right), negative rx -> counterclockwise (left)
        self._rx = speed if direction == "right" else -speed

    def execute(self, robot, cancel_event, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not cancel_event.is_set():
            robot.send_locomotion_command(lx=0.0, ly=0.0, rx=self._rx, ry=0.0)
            time.sleep(0.05)

    def cleanup(self, robot, was_cancelled):
        if not was_cancelled:
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)


class SpeakAction(Action):
    """Speak text via the robot's TTS and optionally mute the voice listener."""

    def __init__(self, text: str, voice_listener=None):
        self._text = text
        self._voice_listener = voice_listener

    def execute(self, robot, cancel_event, duration):
        # Mute the listener so the robot doesn't transcribe its own speech
        if self._voice_listener is not None:
            self._voice_listener.mute(duration)
        # speak() blocks while streaming audio, returns duration
        audio_duration = robot.speak(self._text)
        # Mute for the actual audio length (in case initial estimate was off)
        if self._voice_listener is not None and audio_duration > 0:
            self._voice_listener.mute(audio_duration + 1.0)
        # Idle for the remaining duration
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not cancel_event.is_set():
            time.sleep(0.1)

    def cleanup(self, robot, was_cancelled):
        pass


class StopAction(Action):
    """Stand still."""

    def execute(self, robot, cancel_event, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not cancel_event.is_set():
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)
            time.sleep(0.1)

    def cleanup(self, robot, was_cancelled):
        if not was_cancelled:
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)


class ActionExecutor:
    """Runs one action at a time in a background thread.

    submit() cancels the current action and starts a new one.
    Cancelled actions do not send stop commands — the new action
    takes over immediately for seamless motion transitions.
    """

    def __init__(self, robot: "RobotInterface"):
        self._robot = robot
        self._current_cancel: threading.Event | None = None
        self._current_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def submit(self, action: Action, duration: float) -> None:
        """Cancel any running action and start a new one."""
        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()

            cancel_event = threading.Event()
            self._current_cancel = cancel_event

            thread = threading.Thread(
                target=self._run_action,
                args=(action, cancel_event, duration),
                daemon=True,
                name=f"action-{type(action).__name__}",
            )
            self._current_thread = thread
            thread.start()

    def stop(self) -> None:
        """Cancel current action and send an immediate stop command."""
        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            self._current_cancel = None
            self._current_thread = None
        self._robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)

    def _run_action(self, action: Action, cancel_event: threading.Event, duration: float) -> None:
        try:
            action.execute(self._robot, cancel_event, duration)
        except Exception:
            logger.exception("Action %s failed during execute", type(action).__name__)
        finally:
            was_cancelled = cancel_event.is_set()
            try:
                action.cleanup(self._robot, was_cancelled)
            except Exception:
                logger.exception("Action %s failed during cleanup", type(action).__name__)
