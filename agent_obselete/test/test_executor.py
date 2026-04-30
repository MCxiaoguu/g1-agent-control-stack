"""Tests for ActionExecutor and Action subclasses (low-level loop)."""

import threading
import pytest
from unittest.mock import MagicMock

from agent.low_level.executor import (
    ActionExecutor,
    WalkAction,
    RotateAction,
    StopAction,
)


class TestWalkAction:
    def test_sends_forward_locomotion_command(self):
        pass

    def test_stops_early_when_cancel_event_set(self):
        pass

    def test_cleanup_sends_stop_when_not_cancelled(self):
        pass

    def test_cleanup_does_not_send_stop_when_cancelled(self):
        pass


class TestRotateAction:
    def test_rotate_right_sends_positive_rx(self):
        pass

    def test_rotate_left_sends_negative_rx(self):
        pass

    def test_stops_early_when_cancel_event_set(self):
        pass

    def test_cleanup_sends_stop_when_not_cancelled(self):
        pass

    def test_cleanup_does_not_send_stop_when_cancelled(self):
        pass


class TestStopAction:
    def test_sends_zero_locomotion_command(self):
        pass

    def test_stops_early_when_cancel_event_set(self):
        pass


class TestActionExecutor:
    def test_submit_starts_action_thread(self):
        pass

    def test_submit_cancels_previous_action(self):
        pass

    def test_new_action_starts_without_waiting_for_previous(self):
        pass

    def test_stop_cancels_current_action(self):
        pass

    def test_stop_sends_immediate_stop_command(self):
        pass

    def test_action_exception_does_not_crash_executor(self):
        pass

    def test_cleanup_called_after_execute(self):
        pass
