import json
import logging
import threading
import time

from g1_agent.low_level.monitor import ActionStatus, Monitor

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
    """Dispatches motion commands via a ROS service client.

    The service_call_fn is injected by agent_node — it calls the
    appropriate backend's ~/execute service synchronously and returns
    (success: bool, message: str).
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

        self._monitor.set_active_motion(motion)
        self._current_handle = self._submit(motion, parameters or {})
        return self._current_handle

    def stop(self) -> None:
        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            self._current_cancel = None
        self._call("stop", "{}")

    def _submit(self, motion: str, parameters: dict) -> ActionHandle:
        handle = ActionHandle()

        with self._lock:
            if self._current_cancel is not None:
                self._current_cancel.set()
            cancel_event = threading.Event()
            self._current_cancel = cancel_event

        thread = threading.Thread(
            target=self._run_and_monitor,
            args=(motion, parameters, cancel_event, handle),
            daemon=True,
            name=f"action-{motion}",
        )
        thread.start()
        return handle

    def _run_and_monitor(
        self,
        motion: str,
        parameters: dict,
        cancel_event: threading.Event,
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
            while not cancel_event.is_set():
                params_json = json.dumps(parameters)
                success, message = self._call(motion, params_json)
                if not success:
                    logger.warning("Execute service returned failure: %s", message)
                    cancel_event.set()
                    handle.complete(ActionStatus.FAILED)
                    return
                time.sleep(0.05)
        except Exception:
            logger.exception("Action %s failed", motion)
            cancel_event.set()
            handle.complete(ActionStatus.FAILED)
            return
        finally:
            # Cleanup: zero velocities when this motion thread exits.
            # Equivalent of old Action.cleanup() — ensures the robot stops
            # when motion changes or is cancelled. Adapt this if the bridge
            # protocol changes or new motion backends need different cleanup.
            try:
                self._call("stop", "{}")
            except Exception:
                pass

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
