"""Tests for video ingestion business logic."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from src.video_to_chapters.models import Database
from src.video_to_chapters.video_ingestion import VideoIngestion


def test_parse_frame_rate_fraction():
    """ffprobe fraction strings are parsed without eval."""
    ingestion = VideoIngestion(Database(":memory:"))

    assert ingestion._parse_frame_rate("30000/1001") == 30000 / 1001


def test_parse_frame_rate_malicious_metadata_is_not_executed():
    """Hostile metadata strings are treated as unknown frame rates."""
    ingestion = VideoIngestion(Database(":memory:"))

    assert ingestion._parse_frame_rate("__import__('os').system('touch /tmp/pwned')") == 0.0


def test_parse_frame_rate_overflow_is_isolated():
    """Extreme ffprobe fractions default FPS without dropping all metadata."""
    ingestion = VideoIngestion(Database(":memory:"))
    huge_fraction = f"{10**400}/1"

    assert ingestion._parse_frame_rate(huge_fraction) == 0.0


def test_get_video_metadata_uses_safe_frame_rate_parser(monkeypatch, tmp_path):
    """Metadata extraction keeps valid fields while safely rejecting bad FPS."""
    video_path = tmp_path / "video.mp4"
    payload = {
        "format": {"duration": "42.5"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "not/a/fraction",
                "codec_name": "h264",
            }
        ],
    }

    def fake_run(cmd, **kwargs):
        assert str(video_path) in cmd
        return MagicMock(stdout=json.dumps(payload))

    monkeypatch.setattr("src.video_to_chapters.video_ingestion.subprocess.run", fake_run)
    ingestion = VideoIngestion(Database(":memory:"))

    metadata = ingestion.get_video_metadata(Path(video_path))

    assert metadata == {
        "duration": 42.5,
        "width": 1920,
        "height": 1080,
        "fps": 0.0,
        "codec": "h264",
    }
