"""Tests for Monitor (low-level status watcher)."""

import pytest
from unittest.mock import MagicMock

from g1_agent.low_level.monitor import ActionStatus, Monitor


class TestMonitorCheck:
    def test_returns_running_when_action_in_progress(self):
        pass

    def test_returns_done_when_action_completed(self):
        pass

    def test_returns_failed_when_robot_reports_fault(self):
        pass


class TestMonitorReport:
    def test_report_done_notifies_high_level(self):
        pass

    def test_report_failed_notifies_high_level(self):
        pass
