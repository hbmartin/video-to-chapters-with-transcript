"""Frame extraction module for video analysis."""

from pathlib import Path
from typing import Callable, List, Optional, Tuple
import cv2
from PIL import Image
import numpy as np
from loguru import logger
from .models import Video, Frame, Database
from .config import config


class FrameExtractor:
    """Extract frames from video at specified intervals."""

    def __init__(self, database: Database):
        """Initialize frame extractor."""
        self.db = database
        self.interval_seconds = config.frame_interval_seconds

    def extract_frame_at_time(self, video_path: Path, timestamp: float) -> Optional[Path]:
        """Extract a single frame at specified timestamp."""
        cap = None
        try:
            cap = cv2.VideoCapture(str(video_path))

            # Set position to timestamp
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_number = int(fps * timestamp)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

            # Read frame
            ret, frame = cap.read()
            if not ret:
                logger.error(f"Could not read frame at {timestamp}s")
                return None

            # Generate output path
            output_path = config.frames_dir / f"frame_{video_path.stem}_{timestamp:.0f}s.jpg"

            # Save frame
            cv2.imwrite(str(output_path), frame)
            logger.debug(f"Extracted frame at {timestamp}s to {output_path}")

            return output_path

        except Exception as e:
            logger.error(f"Error extracting frame: {e}")
            return None
        finally:
            if cap:
                cap.release()

    def extract_frames(
        self,
        video_or_id,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[Frame]:
        """Extract frames from video at regular intervals.

        Args:
            video_or_id: Video instance or ID.
            on_progress: Optional callback invoked as (done, total) per frame.
        """
        # Handle both video object and video ID
        if isinstance(video_or_id, int):
            video_id = video_or_id
        else:
            # Try to get ID without triggering session error
            try:
                video_id = video_or_id.id
            except:
                # If that fails, search by file path
                with self.db as session:
                    video_temp = session.query(Video).filter_by(file_path=video_or_id.file_path).first()
                    if not video_temp:
                        logger.error("Could not find video in database")
                        return []
                    video_id = video_temp.id

        # Get fresh video instance within session context
        with self.db as session:
            video_fresh = session.query(Video).filter_by(id=video_id).first()
            if not video_fresh:
                logger.error("Could not find video in database")
                return []
            video_id = video_fresh.id
            video_path = Path(video_fresh.file_path)

        # Check if frames already exist
        with self.db as session:
            existing_frames = session.query(Frame).filter_by(video_id=video_id).all()
            if existing_frames:
                logger.info(f"Found {len(existing_frames)} existing frames for video {video_id}")
                return existing_frames

        frames = []
        cap = None

        try:
            cap = cv2.VideoCapture(str(video_path))

            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0

            logger.info(f"Video duration: {duration:.2f}s, FPS: {fps:.2f}")

            # Calculate frame extraction points
            timestamps = list(range(0, int(duration), self.interval_seconds))
            if not timestamps or timestamps[-1] < duration - 30:  # Add last frame if significant time left
                timestamps.append(int(duration))

            logger.info(f"Extracting {len(timestamps)} frames at {self.interval_seconds}s intervals")

            # Extract frames
            for idx, timestamp in enumerate(timestamps, 1):
                frame_path = self.extract_frame_at_time(video_path, timestamp)
                if on_progress:
                    on_progress(idx, len(timestamps))
                if frame_path:
                    # Save frame record to database
                    with self.db as session:
                        frame = Frame(
                            video_id=video_id,
                            timestamp=timestamp,
                            file_path=str(frame_path)
                        )
                        session.add(frame)
                        session.commit()
                        frames.append(frame)

            logger.success(f"Extracted {len(frames)} frames from video")
            return frames

        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            return frames
        finally:
            if cap:
                cap.release()

    def compare_frames(self, frame1_path: Path, frame2_path: Path) -> float:
        """Compare two frames and return similarity score (0-1)."""
        try:
            # Load images
            img1 = cv2.imread(str(frame1_path))
            img2 = cv2.imread(str(frame2_path))

            if img1 is None or img2 is None:
                logger.error("Could not load images for comparison")
                return 0.0

            # Resize to same size if needed
            if img1.shape != img2.shape:
                height = min(img1.shape[0], img2.shape[0])
                width = min(img1.shape[1], img2.shape[1])
                img1 = cv2.resize(img1, (width, height))
                img2 = cv2.resize(img2, (width, height))

            # Convert to grayscale for comparison
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

            # Calculate structural similarity
            from skimage.metrics import structural_similarity as ssim
            similarity = ssim(gray1, gray2)

            return similarity

        except Exception as e:
            logger.error(f"Error comparing frames: {e}")
            return 0.0

    def get_frame_histogram(self, frame_path: Path) -> Optional[np.ndarray]:
        """Get color histogram of a frame for comparison."""
        try:
            img = cv2.imread(str(frame_path))
            if img is None:
                return None

            # Calculate histograms for each color channel
            hist_b = cv2.calcHist([img], [0], None, [256], [0, 256])
            hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
            hist_r = cv2.calcHist([img], [2], None, [256], [0, 256])

            # Normalize and concatenate
            hist_b = cv2.normalize(hist_b, hist_b).flatten()
            hist_g = cv2.normalize(hist_g, hist_g).flatten()
            hist_r = cv2.normalize(hist_r, hist_r).flatten()

            return np.concatenate([hist_b, hist_g, hist_r])

        except Exception as e:
            logger.error(f"Error calculating histogram: {e}")
            return None

    def detect_scene_changes_simple(self, frames: List[Frame], threshold: float = 0.7) -> List[Tuple[int, float]]:
        """Detect scene changes using simple frame comparison."""
        scene_changes = []

        for i in range(1, len(frames)):
            prev_frame = frames[i-1]
            curr_frame = frames[i]

            similarity = self.compare_frames(
                Path(prev_frame.file_path),
                Path(curr_frame.file_path)
            )

            # Calculate change score (inverse of similarity)
            change_score = 1.0 - similarity

            if change_score > threshold:
                scene_changes.append((i, change_score))
                logger.info(f"Scene change detected at {curr_frame.timestamp}s (score: {change_score:.2f})")

        return scene_changes

    def get_frames_for_video(self, video_id: int) -> List[Frame]:
        """Get all frames for a video from database."""
        with self.db as session:
            return session.query(Frame).filter_by(video_id=video_id).order_by(Frame.timestamp).all()