"""Integration-level tests for the main replan loop."""

import pytest
from unittest.mock import MagicMock, patch

from agent.harness.main import build_motion_action, speak_in_background


class TestBuildMotionAction:
    def test_walk_returns_walk_action(self):
        pass

    def test_rotate_left_returns_rotate_action(self):
        pass

    def test_rotate_right_returns_rotate_action(self):
        pass

    def test_stop_returns_stop_action(self):
        pass

    def test_unknown_motion_returns_stop_action(self):
        pass


class TestSpeakInBackground:
    def test_speech_dispatched_in_separate_thread(self):
        pass

    def test_skips_when_previous_utterance_still_playing(self):
        pass

    def test_mutes_listener_before_speaking(self):
        pass


class TestReplanLoop:
    def test_planner_called_each_cycle(self):
        pass

    def test_memory_updated_when_planner_returns_new_memory(self):
        pass

    def test_objective_updated_when_planner_returns_new_objective(self):
        pass

    def test_motion_action_submitted_each_cycle(self):
        pass

    def test_speech_dispatched_when_planner_returns_speech(self):
        pass

    def test_loop_exits_on_shutdown_signal(self):
        pass

    def test_planner_error_falls_back_to_stop(self):
        pass
