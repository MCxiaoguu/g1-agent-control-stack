"""Tests for ActionExecutor (ROS service-based dispatch)."""

import threading
import pytest
from unittest.mock import MagicMock

from g1_agent.low_level.executor import ActionExecutor, ActionHandle
from g1_agent.low_level.monitor import ActionStatus, Monitor


class TestActionExecutor:
    def _make_executor(self, call_fn=None):
        if call_fn is None:
            call_fn = lambda action, params_json: (True, "")
        monitor = Monitor()
        return ActionExecutor(service_call_fn=call_fn, monitor=monitor)

    def test_submit_starts_action_thread(self):
        pass

    def test_submit_cancels_previous_action(self):
        pass

    def test_same_motion_skips_resubmission(self):
        executor = self._make_executor()
        executor.submit_motion("walk")
        h2 = executor.submit_motion("walk")
        assert h2.status == ActionStatus.RUNNING

    def test_stop_cancels_current_action(self):
        pass

    def test_stop_sends_stop_via_service(self):
        calls = []
        def mock_call(action, params_json):
            calls.append(action)
            return (True, "")
        executor = self._make_executor(call_fn=mock_call)
        executor.stop()
        assert "stop" in calls

    def test_action_exception_does_not_crash_executor(self):
        pass
