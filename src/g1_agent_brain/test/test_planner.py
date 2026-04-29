"""Tests for GeminiAgent (high-level planner)."""

import pytest
from unittest.mock import MagicMock
import numpy as np

from g1_agent.high_level.planner import GeminiAgent


class TestGeminiAgentInitialize:
    def test_initialize_creates_client(self):
        pass

    def test_initialize_with_invalid_key_raises(self):
        pass


class TestGeminiAgentGetAction:
    def test_returns_motion_key(self):
        pass

    def test_falls_back_to_stop_on_api_error(self):
        pass

    def test_falls_back_to_stop_when_no_function_call_in_response(self):
        pass

    def test_sends_camera_frame_when_provided(self):
        pass

    def test_omits_camera_when_frame_is_none(self):
        pass

    def test_sends_audio_when_bytes_exceed_wav_header(self):
        pass

    def test_sends_no_audio_placeholder_when_audio_is_empty(self):
        pass

    def test_memory_and_objective_passed_as_text_parts(self):
        pass

    def test_unknown_motion_value_returns_stop(self):
        pass
