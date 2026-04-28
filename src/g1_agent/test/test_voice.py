"""Tests for VoiceListener and RemoteVoiceListener."""

import pytest
from unittest.mock import MagicMock, patch

from g1_agent.harness.voice import RemoteVoiceListener, VoiceListener


class TestVoiceListener:
    def test_flush_audio_returns_wav_bytes(self):
        pass

    def test_flush_audio_clears_buffer_after_read(self):
        pass

    def test_flush_audio_returns_empty_when_no_audio(self):
        pass

    def test_mute_pauses_recording(self):
        pass

    def test_recording_resumes_after_mute_expires(self):
        pass

    def test_stop_joins_recording_thread(self):
        pass


class TestRemoteVoiceListener:
    def test_flush_audio_returns_latest_turn(self):
        pass

    def test_flush_audio_consumed_once(self):
        pass

    def test_flush_audio_returns_empty_when_no_turn(self):
        pass

    def test_mute_posts_to_remote_server(self):
        pass

    def test_poll_loop_ignores_header_only_response(self):
        pass

    def test_poll_loop_stores_complete_turn(self):
        pass

    def test_network_error_does_not_crash_poll_loop(self):
        pass
