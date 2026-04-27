import logging
import threading
import time
from abc import ABC, abstractmethod

from agent.interaction.robot_interface import RobotInterface
from agent.low_level.monitor import ActionStatus, Monitor

logger = logging.getLogger(__name__)

class Action(ABC):
    """A single controller handed down from the high-level loop.

    To add a new action:
      1. Subclass Action, implement execute() and cleanup()
      2. Add an enum value to the planner's tool declaration
      3. Add a case to ActionExecutor.submit_motion()
    """

    @abstractmethod
    def execute(self, robot: RobotInterface, cancel_event: threading.Event, duration: float) -> None:
        """Run the controller until done or cancel_event is set."""
        ...

    @abstractmethod
    def cleanup(self, robot: RobotInterface, was_cancelled: bool) -> None:
        """Called after execute() returns. Send stop only if not superseded."""
        ...


class WalkAction(Action):  #TODO: change to Walkto (x,y) or others. Subject to change and further design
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
    def __init__(self, direction: str, speed: float = 0.4):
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
    def __init__(self, text: str, voice_listener=None):
        self._text = text
        self._voice_listener = voice_listener

    def execute(self, robot, cancel_event, duration):
        if self._voice_listener is not None:
            self._voice_listener.mute(duration)
        audio_duration = robot.speak(self._text)
        if self._voice_listener is not None and audio_duration > 0:
            self._voice_listener.mute(audio_duration + 1.0)
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not cancel_event.is_set():
            time.sleep(0.1)

    def cleanup(self, robot, was_cancelled):
        pass


class StopAction(Action):
    def execute(self, robot, cancel_event, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline and not cancel_event.is_set():
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)
            time.sleep(0.1)

    def cleanup(self, robot, was_cancelled):
        if not was_cancelled:
            robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)


class GestureAction(Action):
    def __init__(self, name: str):
        self._name = name

    def execute(self, robot, cancel_event, duration):
        robot.execute_gesture(self._name)
        # Wait for gesture to settle, checking for cancellation
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not cancel_event.is_set():
            time.sleep(0.05)

    def cleanup(self, robot, was_cancelled):
        robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)


class ActionHandle:
    """Per-submission result handle. Scoped so old threads can't pollute new submissions."""

    def __init__(self):
        self.done = threading.Event()
        self.status: ActionStatus = ActionStatus.RUNNING
        self._lock = threading.Lock()

    def complete(self, status: ActionStatus) -> bool:
        """Set status and signal done. Returns False if already completed (stale thread)."""
        with self._lock:
            if self.done.is_set():
                return False
            self.status = status
            self.done.set()
            return True


class ActionExecutor:
    """Low-level loop: executes actions, monitors at ~50ms, signals completion.

    The high-level loop calls submit_motion() which returns an ActionHandle.
    The executor runs the action in a background thread while the monitor
    polls robot state. When the action finishes, the handle is signaled.
    Old handles are invalidated on new submissions so stale threads are harmless.
    """

    def __init__(self, robot: RobotInterface, monitor: Monitor):
        self._robot = robot
        self._monitor = monitor
        self._current_cancel: threading.Event | None = None
        self._lock = threading.Lock()

    GESTURE_NAMES = {
        "wave_hand", "shake_hand", "release arm", "two-hand kiss",
        "left kiss", "right kiss", "hands up", "clap", "high five",
        "hug", "heart", "right heart", "reject", "right hand up",
        "x-ray", "face wave", "high wave",
    }

    def submit_motion(self, motion: str, duration: float) -> ActionHandle:
        """Translate a motion string and start execution. Returns a handle to wait on."""
        motion_map = {
            "walk": WalkAction,
            "rotate_left": lambda: RotateAction(direction="left"),
            "rotate_right": lambda: RotateAction(direction="right"),
            "stop": StopAction,
        }

        if motion in motion_map:
            action = motion_map[motion]()
        elif motion in self.GESTURE_NAMES:
            action = GestureAction(motion)
        else:
            logger.warning("Unknown motion '%s', defaulting to stop", motion)
            action = StopAction()

        self._monitor.set_active_motion(motion)
        return self._submit(action, duration)

    def stop(self) -> None:
        """Cancel current action and send an immediate stop command."""
        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            self._current_cancel = None
        self._robot.send_locomotion_command(0.0, 0.0, 0.0, 0.0)

    def _submit(self, action: Action, duration: float) -> ActionHandle:
        handle = ActionHandle()

        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()

            cancel_event = threading.Event()
            self._current_cancel = cancel_event

        thread = threading.Thread( #using thread. 
            target=self._run_and_monitor,
            args=(action, cancel_event, duration, handle),
            daemon=True,
            name=f"action-{type(action).__name__}",
        )
        thread.start()
        return handle

    def _run_and_monitor(
        self,
        action: Action,
        cancel_event: threading.Event,
        duration: float,
        handle: ActionHandle,
    ) -> None:
        monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(cancel_event, handle),
            daemon=True,
            name="monitor-poll",
        )
        monitor_thread.start()

        try:
            action.execute(self._robot, cancel_event, duration) #better callback from action.execute()?
        except Exception:
            logger.exception("Action %s failed during execute", type(action).__name__)
            cancel_event.set()
            handle.complete(ActionStatus.FAILED)
            return
        finally:
            was_cancelled = cancel_event.is_set()
            try:
                action.cleanup(self._robot, was_cancelled)
            except Exception:
                logger.exception("Action %s failed during cleanup", type(action).__name__)

        # Natural completion — complete only if handle hasn't been set already
        # (monitor may have set FAILED, or a new submit may have cancelled us)
        handle.complete(ActionStatus.DONE)

    def _monitor_loop(self, cancel_event: threading.Event, handle: ActionHandle) -> None:
        while not cancel_event.is_set():
            status = self._monitor.check()
            if status == ActionStatus.FAILED:
                logger.warning("Monitor detected failure, cancelling action")
                cancel_event.set()
                handle.complete(ActionStatus.FAILED)
                return
            if status == ActionStatus.DONE:
                cancel_event.set()
                handle.complete(ActionStatus.DONE)
                return
            time.sleep(0.05)
