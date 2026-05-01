import json
import logging
import threading
import time

from g1_agent_brain.low_level.monitor import ActionStatus, Monitor

logger = logging.getLogger(__name__)


class ActionHandle:

    def __init__(self):
        self.done = threading.Event()
        self.status: ActionStatus = ActionStatus.RUNNING
        self._lock = threading.Lock()

    def complete(self, status: ActionStatus) -> bool:
        with self._lock:
            if self.done.is_set():
                return False
            self.status = status
            self.done.set()
            return True


class ActionExecutor:
    """Dispatches motion mode activations via the ActivateMode service.

    The service_call_fn is injected by agent_node — it calls
    /motion_mode_manager/activate_mode and returns (success, message).
    A single call per mode change since the MotionModeManager owns
    the continuous control loop.
    """

    def __init__(self, service_call_fn, monitor: Monitor):
        self._call = service_call_fn
        self._monitor = monitor
        self._current_cancel: threading.Event | None = None
        self._current_handle: ActionHandle = ActionHandle()
        self._lock = threading.Lock()

    def get_active_motion(self) -> str:
        return self._monitor.get_active_motion()

    def submit_motion(self, motion: str, parameters: dict | None = None) -> ActionHandle:
        if motion == self._monitor.get_active_motion():
            self._current_handle = ActionHandle()
            return self._current_handle

        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            cancel_event = threading.Event()
            self._current_cancel = cancel_event

        params_json = json.dumps(parameters or {})
        success, message = self._call(motion, params_json)
        if not success:
            logger.warning("Failed to activate mode '%s': %s", motion, message)

        self._monitor.set_active_motion(motion)
        handle = ActionHandle()
        self._current_handle = handle

        threading.Thread(
            target=self._monitor_loop,
            args=(cancel_event, handle),
            daemon=True,
            name=f"monitor-{motion}",
        ).start()

        return handle

    def stop(self) -> None:
        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            self._current_cancel = None
        self._call("no_op", "{}")
        self._monitor.set_active_motion("no_op")

    def _monitor_loop(self, cancel_event: threading.Event, handle: ActionHandle) -> None:
        while not cancel_event.is_set():
            status = self._monitor.check()
            if status == ActionStatus.FAILED:
                logger.warning("Monitor detected failure")
                cancel_event.set()
                handle.complete(ActionStatus.FAILED)
                return
            if status == ActionStatus.DONE:
                cancel_event.set()
                handle.complete(ActionStatus.DONE)
                return
            time.sleep(0.05)
