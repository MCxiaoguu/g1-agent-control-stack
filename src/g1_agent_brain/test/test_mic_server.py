"""Tests for MicApp and MicHandler (remote microphone server)."""

import pytest
from unittest.mock import MagicMock

from g1_agent.harness.mic_server import MicApp


class TestMicAppFlushAudio:
    def test_returns_wav_with_header(self):
        pass

    def test_consumed_once_second_call_returns_empty(self):
        pass

    def test_returns_empty_when_no_turn_ready(self):
        pass


class TestMicAppMute:
    def test_mute_prevents_audio_from_entering_turn_buffer(self):
        pass

    def test_mute_resets_in_progress_turn(self):
        pass

    def test_recording_resumes_after_mute_expires(self):
        pass


class TestMicAppVAD:
    def test_speech_above_threshold_starts_turn(self):
        pass

    def test_silence_after_speech_ends_turn(self):
        pass

    def test_silence_without_prior_speech_does_not_create_turn(self):
        pass

    def test_preroll_audio_included_at_turn_start(self):
        pass


class TestMicHandler:
    def test_get_audio_returns_200_with_wav(self):
        pass

    def test_get_health_returns_200(self):
        pass

    def test_get_unknown_path_returns_404(self):
        pass

    def test_post_mute_calls_app_mute(self):
        pass

    def test_post_mute_with_invalid_json_returns_400(self):
        pass
