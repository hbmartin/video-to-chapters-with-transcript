"""Visual change detection using Google Gemini Vision API."""

from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from PIL import Image

from .config import config
from .gemini import FrameComparison, GeminiClient, GeminiError
from .models import Database, Frame

FRAME_COMPARISON_PROMPT = """
Compare these two consecutive video frames and analyze the visual changes between them.

Scoring guidelines for change_score:
- 0.0-0.2: Minimal change (same scene, minor movements)
- 0.2-0.4: Small change (camera movement, person gestures)
- 0.4-0.6: Moderate change (new person, significant object movement)
- 0.6-0.8: Large change (scene transition, major composition change)
- 0.8-1.0: Complete change (entirely different scene/location)

Focus on significant visual elements like:
- Scene/location changes
- People entering/leaving
- Camera angle changes
- Major object movements
- Lighting changes
"""


class VisualAnalysisError(Exception):
    """Raised when visual analysis fails for a frame pair."""


class VisualAnalyzer:
    """Analyze visual changes between frames using Gemini Vision."""

    def __init__(self, database: Database, use_mock: Optional[bool] = None):
        """Initialize visual analyzer.

        Args:
            database: Database handle.
            use_mock: Explicitly use fake analysis instead of calling Gemini.
                Defaults to config.mock_mode. Never enabled implicitly.
        """
        self.db = database
        self.use_mock = config.mock_mode if use_mock is None else use_mock
        self.client: Optional[GeminiClient] = None
        if not self.use_mock:
            self.client = GeminiClient()

    def analyze_frame_pair_mock(self, frame1: Frame, frame2: Frame) -> Tuple[float, str]:
        """Deterministic fake analysis for testing (explicit opt-in only)."""
        # Score grows with the gap between frames so threshold logic is exercised
        time_diff = abs(frame2.timestamp - frame1.timestamp)
        change_score = max(0.0, min(1.0, time_diff / 600))
        description = f"Mock analysis: {time_diff:.0f}s apart (no API call made)"
        return change_score, description

    def analyze_frame_pair(self, frame1: Frame, frame2: Frame) -> Tuple[float, str]:
        """Analyze visual changes between two frames using Gemini Vision.

        Raises VisualAnalysisError if the API fails after retries; never
        substitutes fabricated scores for real analysis.
        """
        # Check if already analyzed
        if frame2.visual_change_score is not None:
            logger.debug(f"Frame {frame2.id} already analyzed")
            return frame2.visual_change_score, frame2.visual_change_description or ""

        if self.use_mock:
            change_score, description = self.analyze_frame_pair_mock(frame1, frame2)
        else:
            try:
                img1 = Image.open(frame1.file_path)
                img2 = Image.open(frame2.file_path)
                result = self.client.generate_structured(
                    [FRAME_COMPARISON_PROMPT, img1, img2], FrameComparison
                )
            except (GeminiError, OSError) as e:
                raise VisualAnalysisError(
                    f"Failed to analyze frames at {frame1.timestamp}s/{frame2.timestamp}s: {e}"
                ) from e
            change_score = max(0.0, min(1.0, result.change_score))
            description = result.description

        self._save_analysis(frame2, change_score, description)
        logger.info(f"Frame {frame2.timestamp}s: Change score {change_score:.2f} - {description}")
        return change_score, description

    def _save_analysis(self, frame: Frame, change_score: float, description: str) -> None:
        """Persist analysis results for a frame."""
        with self.db as session:
            db_frame = session.query(Frame).filter_by(id=frame.id).first()
            if db_frame:
                db_frame.visual_change_score = change_score
                db_frame.visual_change_description = description
                session.commit()
        # Keep the in-memory instance consistent with the database
        frame.visual_change_score = change_score
        frame.visual_change_description = description

    def analyze_all_frames(self, frames: List[Frame]) -> List[Tuple[Frame, float, str]]:
        """Analyze all frame pairs for visual changes.

        Frame pairs that fail after retries are skipped with an error logged;
        they are never filled in with fabricated scores.
        """
        if len(frames) < 2:
            logger.warning("Need at least 2 frames for analysis")
            return []

        results = []
        failures = 0

        for prev_frame, curr_frame in zip(frames, frames[1:]):
            logger.info(f"Analyzing frames at {prev_frame.timestamp}s and {curr_frame.timestamp}s")
            try:
                change_score, description = self.analyze_frame_pair(prev_frame, curr_frame)
            except VisualAnalysisError as e:
                failures += 1
                logger.error(str(e))
                continue
            results.append((curr_frame, change_score, description))

        if failures:
            logger.error(f"{failures} of {len(frames) - 1} frame pairs could not be analyzed")

        return results

    def detect_scene_boundaries(self, frames: List[Frame], threshold: Optional[float] = None) -> List[Frame]:
        """Detect scene boundaries based on visual change scores."""
        if threshold is None:
            threshold = config.visual_change_threshold

        scene_boundaries = []

        # Analyze any frames that have not been analyzed yet
        unanalyzed = [f for f in frames[1:] if f.visual_change_score is None]
        if unanalyzed:
            self.analyze_all_frames(frames)

        # Find boundaries based on threshold
        for frame in frames[1:]:  # Skip first frame
            if frame.visual_change_score and frame.visual_change_score >= threshold:
                scene_boundaries.append(frame)
                logger.info(f"Scene boundary at {frame.timestamp}s (score: {frame.visual_change_score:.2f})")

        return scene_boundaries

    def get_visual_summary(self, frames: List[Frame]) -> Dict[str, Any]:
        """Get summary statistics of visual changes."""
        scores = [f.visual_change_score for f in frames if f.visual_change_score is not None]

        if not scores:
            return {
                'total_frames': len(frames),
                'analyzed_frames': 0,
                'average_change': 0,
                'max_change': 0,
                'min_change': 0,
                'scene_changes': 0
            }

        scene_changes = sum(1 for s in scores if s >= config.visual_change_threshold)

        return {
            'total_frames': len(frames),
            'analyzed_frames': len(scores),
            'average_change': sum(scores) / len(scores),
            'max_change': max(scores),
            'min_change': min(scores),
            'scene_changes': scene_changes
        }
