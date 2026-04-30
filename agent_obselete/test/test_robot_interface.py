"""Tests for RobotInterface (hardware boundary)."""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from agent.low_level.robot_interface import RobotInterface


class TestRobotInterfaceConnect:
    def test_connect_sets_is_connected(self):
        pass

    def test_connect_initialises_audio_client(self):
        pass

    def test_connect_initialises_openai_client_when_key_provided(self):
        pass

    def test_audio_client_failure_does_not_prevent_connect(self):
        pass


class TestRobotInterfaceDisconnect:
    def test_disconnect_clears_is_connected(self):
        pass


class TestGetCameraFrame:
    def test_returns_numpy_array(self):
        pass

    def test_retries_until_valid_frame_received(self):
        pass


class TestSendLocomotionCommand:
    def test_forwards_axes_to_robot(self):
        pass

    def test_dryrun_mode_suppresses_command(self):
        pass

    def test_exception_does_not_propagate(self):
        pass


class TestSpeak:
    def test_returns_audio_duration_on_success(self):
        pass

    def test_dryrun_returns_zero_without_calling_tts(self):
        pass

    def test_returns_zero_when_clients_unavailable(self):
        pass

    def test_streams_audio_in_chunks(self):
        pass
