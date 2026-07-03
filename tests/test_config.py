"""Tests for configuration module."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.video_to_chapters.config import Config


def test_config_defaults():
    """Test default configuration values."""
    config = Config()

    assert config.database_path == "video_chapters.db"
    assert config.frame_interval_seconds == 30
    assert config.visual_change_threshold == 0.5
    assert config.gemini_max_workers == 4
    assert config.gemini_request_timeout_seconds == 120
    assert config.assemblyai_transcription_timeout_seconds == 3600
    assert isinstance(config.output_dir, Path)
    assert isinstance(config.frames_dir, Path)
    assert isinstance(config.transcripts_dir, Path)


def test_config_from_env(tmp_path):
    """Test configuration from environment variables."""
    env = {
        "ASSEMBLYAI_API_KEY": "test-key-123",
        "GEMINI_API_KEY": "test-gemini-456",
        "DATABASE_PATH": str(tmp_path / "test.db"),
        "OUTPUT_DIR": str(tmp_path / "output"),
        "FRAMES_DIR": str(tmp_path / "frames"),
        "TRANSCRIPTS_DIR": str(tmp_path / "transcripts"),
        "VISUAL_CHANGE_THRESHOLD": "0.75",
        "GEMINI_REQUEST_TIMEOUT_SECONDS": "15.5",
        "ASSEMBLYAI_TRANSCRIPTION_TIMEOUT_SECONDS": "45",
    }
    with patch.dict(os.environ, env):
        config = Config()

        assert config.assemblyai_api_key == "test-key-123"
        assert config.gemini_api_key == "test-gemini-456"
        assert config.database_path == str(tmp_path / "test.db")
        assert config.output_dir == tmp_path / "output"
        assert config.frames_dir == tmp_path / "frames"
        assert config.transcripts_dir == tmp_path / "transcripts"
        assert config.visual_change_threshold == 0.75
        assert config.gemini_request_timeout_seconds == 15.5
        assert config.assemblyai_transcription_timeout_seconds == 45


def test_config_validate_with_keys():
    """Test configuration validation with API keys."""
    config = Config()
    config.assemblyai_api_key = "key1"
    config.gemini_api_key = "key2"

    assert config.validate() is True


def test_config_validate_without_keys():
    """Test configuration validation without API keys."""
    config = Config()
    config.assemblyai_api_key = ""
    config.gemini_api_key = ""

    assert config.validate() is False


def test_config_validate_mock_mode_skips_api_key_warnings():
    """Explicit mock mode does not require real API keys."""
    config = Config()
    config.mock_mode = True
    config.assemblyai_api_key = ""
    config.gemini_api_key = ""

    assert config.validate() is True


def test_config_validate_can_skip_api_keys_for_explicit_mock_cli_flag():
    """The --mock CLI path can validate numeric config without requiring API keys."""
    config = Config()
    config.assemblyai_api_key = ""
    config.gemini_api_key = ""

    assert config.validate(require_api_keys=False) is True


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("frame_interval_seconds", 0),
        ("gemini_max_workers", 0),
        ("gemini_request_timeout_seconds", 0),
        ("assemblyai_transcription_timeout_seconds", -1),
        ("visual_change_threshold", 1.1),
        ("visual_change_threshold", -0.1),
    ],
)
def test_config_validate_rejects_invalid_numeric_ranges(attr, value):
    """Bad numeric config is rejected before clients consume it."""
    config = Config()
    config.mock_mode = True
    setattr(config, attr, value)

    assert config.validate() is False


def test_config_does_not_create_directories_on_init(tmp_path):
    """Config construction should not write directories as an import side effect."""
    config = Config()
    config.output_dir = tmp_path / "output"
    config.frames_dir = tmp_path / "frames"
    config.transcripts_dir = tmp_path / "transcripts"

    assert not config.output_dir.exists()
    assert not config.frames_dir.exists()
    assert not config.transcripts_dir.exists()


def test_config_ensure_directories(tmp_path):
    """Output directories are created explicitly before generated writes."""
    config = Config()
    config.output_dir = tmp_path / "output"
    config.frames_dir = tmp_path / "frames"
    config.transcripts_dir = tmp_path / "transcripts"

    config.ensure_directories()

    assert config.output_dir.exists()
    assert config.frames_dir.exists()
    assert config.transcripts_dir.exists()
