"""Tests for configuration module."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from src.video_to_chapters.config import Config


def test_config_defaults():
    """Test default configuration values."""
    config = Config()

    assert config.database_path == "video_chapters.db"
    assert config.frame_interval_seconds == 30
    assert config.visual_change_threshold == 0.5
    assert config.gemini_max_workers == 4
    assert isinstance(config.output_dir, Path)
    assert isinstance(config.frames_dir, Path)
    assert isinstance(config.transcripts_dir, Path)


@patch.dict(
    os.environ,
    {
        "ASSEMBLYAI_API_KEY": "test-key-123",
        "GEMINI_API_KEY": "test-gemini-456",
        "DATABASE_PATH": "/tmp/test.db",
        "OUTPUT_DIR": "/tmp/output",
        "FRAMES_DIR": "/tmp/frames",
        "TRANSCRIPTS_DIR": "/tmp/transcripts",
    },
)
def test_config_from_env():
    """Test configuration from environment variables."""
    config = Config()

    assert config.assemblyai_api_key == "test-key-123"
    assert config.gemini_api_key == "test-gemini-456"
    assert config.database_path == "/tmp/test.db"
    assert config.output_dir == Path("/tmp/output")
    assert config.frames_dir == Path("/tmp/frames")
    assert config.transcripts_dir == Path("/tmp/transcripts")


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


def test_config_creates_directories():
    """Test that configuration creates output directories."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = Path(tmpdir) / "test_output"

        config = Config()
        config.output_dir = base_dir / "output"
        config.frames_dir = base_dir / "frames"
        config.transcripts_dir = base_dir / "transcripts"

        # Trigger directory creation
        config.__post_init__()

        assert config.output_dir.exists()
        assert config.frames_dir.exists()
        assert config.transcripts_dir.exists()
