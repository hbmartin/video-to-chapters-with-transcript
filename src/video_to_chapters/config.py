"""Configuration management for video chapter generator."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Load environment variables
load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Config:
    """Application configuration.

    Environment variables are read at instantiation time (via default
    factories), not at import time, so tests and callers can override them.
    """

    # API Keys
    assemblyai_api_key: str = field(default_factory=lambda: _env("ASSEMBLYAI_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))

    # Gemini model used for frame descriptions and chapter summaries
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))

    # Explicit opt-in to fake data when no API keys are available (testing only)
    mock_mode: bool = field(default_factory=lambda: _env("MOCK_MODE", "").lower() in ("1", "true", "yes"))

    # Database
    database_path: str = field(default_factory=lambda: _env("DATABASE_PATH", "video_chapters.db"))

    # Frame extraction. Scene scoring is local (free), so sampling can be much
    # finer than when every pair cost an API call.
    frame_interval_seconds: int = field(default_factory=lambda: int(_env("FRAME_INTERVAL_SECONDS", "30")))

    # Visual change detection
    visual_change_threshold: float = field(
        default_factory=lambda: float(_env("VISUAL_CHANGE_THRESHOLD", "0.5"))
    )

    # Concurrent Gemini calls for boundary descriptions and chapter summaries
    gemini_max_workers: int = field(default_factory=lambda: int(_env("GEMINI_MAX_WORKERS", "4")))
    gemini_request_timeout_seconds: float = field(
        default_factory=lambda: float(_env("GEMINI_REQUEST_TIMEOUT_SECONDS", "120"))
    )

    # Total deadline for the blocking AssemblyAI transcription call
    assemblyai_transcription_timeout_seconds: float = field(
        default_factory=lambda: float(_env("ASSEMBLYAI_TRANSCRIPTION_TIMEOUT_SECONDS", "3600"))
    )

    # Output paths
    output_dir: Path = field(default_factory=lambda: Path(_env("OUTPUT_DIR", "./output")))
    frames_dir: Path = field(default_factory=lambda: Path(_env("FRAMES_DIR", "./output/frames")))
    transcripts_dir: Path = field(
        default_factory=lambda: Path(_env("TRANSCRIPTS_DIR", "./output/transcripts"))
    )

    def ensure_directories(self) -> None:
        """Create output directories before writing generated artifacts."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

    def validate(self, require_api_keys: bool = True) -> bool:
        """Validate configuration."""
        is_valid = True

        positive_numbers = {
            "FRAME_INTERVAL_SECONDS": self.frame_interval_seconds,
            "GEMINI_MAX_WORKERS": self.gemini_max_workers,
            "GEMINI_REQUEST_TIMEOUT_SECONDS": self.gemini_request_timeout_seconds,
            "ASSEMBLYAI_TRANSCRIPTION_TIMEOUT_SECONDS": self.assemblyai_transcription_timeout_seconds,
        }
        for name, value in positive_numbers.items():
            if value <= 0:
                logger.warning(f"{name} must be greater than 0")
                is_valid = False

        if not 0.0 <= self.visual_change_threshold <= 1.0:
            logger.warning("VISUAL_CHANGE_THRESHOLD must be between 0.0 and 1.0")
            is_valid = False

        if self.mock_mode or not require_api_keys:
            return is_valid

        if not self.assemblyai_api_key:
            logger.warning("ASSEMBLYAI_API_KEY not set in environment")
            is_valid = False

        if not self.gemini_api_key:
            logger.warning("GEMINI_API_KEY not set in environment")
            is_valid = False

        return is_valid


# Global config instance
config = Config()
