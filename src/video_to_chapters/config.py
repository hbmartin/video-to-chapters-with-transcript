"""Configuration management for video chapter generator."""

import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv
from loguru import logger

# Load environment variables
load_dotenv()


@dataclass
class Config:
    """Application configuration."""

    # API Keys
    assemblyai_api_key: str = os.getenv("ASSEMBLYAI_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")

    # Database
    database_path: str = os.getenv("DATABASE_PATH", "video_chapters.db")

    # Frame extraction
    frame_interval_seconds: int = 120  # 2 minutes

    # Visual change detection
    visual_change_threshold: float = 0.5  # Default threshold for scene changes

    # Output paths
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "./output"))
    frames_dir: Path = Path(os.getenv("FRAMES_DIR", "./output/frames"))
    transcripts_dir: Path = Path(os.getenv("TRANSCRIPTS_DIR", "./output/transcripts"))

    def __post_init__(self):
        """Create output directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)

    def validate(self) -> bool:
        """Validate configuration."""
        is_valid = True

        if not self.assemblyai_api_key:
            logger.warning("ASSEMBLYAI_API_KEY not set in environment")
            is_valid = False

        if not self.gemini_api_key:
            logger.warning("GEMINI_API_KEY not set in environment")
            is_valid = False

        return is_valid


# Global config instance
config = Config()