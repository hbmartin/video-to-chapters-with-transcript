"""Video ingestion module for processing video files."""

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from loguru import logger

from .models import Database, Video


class VideoIngestion:
    """Handle video file ingestion and validation."""

    SUPPORTED_FORMATS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]

    def __init__(self, database: Database):
        """Initialize video ingestion handler."""
        self.db = database

    def _parse_frame_rate(self, frame_rate: str | None) -> float:
        """Parse ffprobe's r_frame_rate safely.

        ffprobe normally returns a fraction string like ``30000/1001``. Treat
        missing, zero, or malformed values as unknown instead of evaluating
        metadata as code.
        """
        if not frame_rate:
            return 0.0

        try:
            return float(Fraction(frame_rate))
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            logger.warning(f"Could not parse frame rate '{frame_rate}': {e}")
            return 0.0

    def validate_file(self, file_path: Path) -> bool:
        """Validate video file format and integrity."""
        # Check if file exists
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return False

        # Check file extension
        if file_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            logger.error(f"Unsupported file format: {file_path.suffix}")
            logger.info(f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}")
            return False

        # Check if file is readable
        if not os.access(file_path, os.R_OK):
            logger.error(f"File is not readable: {file_path}")
            return False

        logger.info(f"File validation successful: {file_path}")
        return True

    def get_video_metadata(self, file_path: Path) -> dict[str, Any] | None:
        """Extract video metadata using ffprobe."""
        try:
            cmd = [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(file_path),
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            metadata = json.loads(result.stdout)

            # Extract duration
            duration = float(metadata.get("format", {}).get("duration", 0))

            # Find video stream
            video_stream = None
            for stream in metadata.get("streams", []):
                if stream["codec_type"] == "video":
                    video_stream = stream
                    break

            return {
                "duration": duration,
                "width": int(video_stream.get("width", 0)) if video_stream else 0,
                "height": int(video_stream.get("height", 0)) if video_stream else 0,
                "fps": self._parse_frame_rate(video_stream.get("r_frame_rate")) if video_stream else 0,
                "codec": video_stream.get("codec_name", "unknown") if video_stream else "unknown",
            }

        except subprocess.CalledProcessError as e:
            logger.error(f"Error running ffprobe: {e}")
            return None
        except Exception as e:
            logger.error(f"Error extracting metadata: {e}")
            return None

    def _get_duration_opencv(self, file_path: Path) -> float:
        """Fallback duration probe using OpenCV when ffprobe is unavailable."""
        import cv2

        cap = cv2.VideoCapture(str(file_path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            return frames / fps if fps > 0 else 0.0
        finally:
            cap.release()

    def ingest_video(self, file_path: str) -> Video | None:
        """Ingest a video file and save to database."""
        file_path = Path(file_path).resolve()

        # Validate file
        if not self.validate_file(file_path):
            return None

        # Get metadata
        metadata = self.get_video_metadata(file_path)
        if not metadata:
            logger.warning("Could not extract video metadata with ffprobe, trying OpenCV")
            metadata = {"duration": self._get_duration_opencv(file_path)}

        # Check if video already exists in database
        existing_id = None
        with self.db as session:
            existing = session.query(Video).filter_by(file_path=str(file_path)).first()
            if existing:
                logger.info(f"Video already in database: {file_path}")
                existing_id = existing.id

        # Return fresh instance from new session if exists
        if existing_id:
            with self.db as session:
                return session.query(Video).filter_by(id=existing_id).first()

        # Create new video record
        with self.db as session:
            video = Video(file_path=str(file_path), file_name=file_path.name, duration=metadata["duration"])

            session.add(video)
            session.commit()

            # Need to refresh to get the ID
            session.refresh(video)
            video_id = video.id

            logger.success(f"Video ingested successfully: {file_path}")
            logger.info(f"Duration: {metadata['duration']:.2f} seconds")
            if metadata.get("width"):
                logger.info(f"Resolution: {metadata['width']}x{metadata['height']}")
                logger.info(f"FPS: {metadata['fps']:.2f}")

        # Return a fresh instance from a new session to avoid detached instance errors
        with self.db as session:
            return session.query(Video).filter_by(id=video_id).first()

    def get_video_by_id(self, video_id: int) -> Video | None:
        """Get video by ID from database."""
        with self.db as session:
            return session.query(Video).filter_by(id=video_id).first()

    def get_video_by_path(self, file_path: str) -> Video | None:
        """Get video by file path from database."""
        with self.db as session:
            return session.query(Video).filter_by(file_path=str(Path(file_path).resolve())).first()
