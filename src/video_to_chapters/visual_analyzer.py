"""Visual change analysis: local scene scoring plus Gemini boundary descriptions.

Change *scores* are computed locally (free, fast) by SceneDetector for every
adjacent frame pair. Gemini is only called to *describe* the frames around
detected scene boundaries, and those calls run in parallel.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from loguru import logger
from PIL import Image

from .config import config
from .gemini import FrameChangeDescription, GeminiClient, GeminiError
from .models import Database, Frame
from .scene_detector import SceneDetector

BOUNDARY_DESCRIPTION_PROMPT = """
These are two consecutive frames from a video where a scene change was detected.
Briefly describe what changed between them, focusing on:
- Scene/location changes
- People entering/leaving
- Camera angle changes
- Major object movements
- Lighting changes
"""


class VisualAnalysisError(Exception):
    """Raised when visual analysis fails for a frame pair."""


class VisualAnalyzer:
    """Detect scene changes locally and describe them with Gemini Vision."""

    def __init__(
        self,
        database: Database,
        use_mock: bool | None = None,
        max_workers: int | None = None,
    ):
        """Initialize visual analyzer.

        Args:
            database: Database handle.
            use_mock: Explicitly use fake analysis instead of calling Gemini.
                Defaults to config.mock_mode. Never enabled implicitly.
            max_workers: Concurrent Gemini description calls.
                Defaults to config.gemini_max_workers.
        """
        self.db = database
        self.use_mock = config.mock_mode if use_mock is None else use_mock
        self.max_workers = max_workers or config.gemini_max_workers
        self.detector = SceneDetector()
        self.client: GeminiClient | None = None
        if not self.use_mock:
            self.client = GeminiClient()

    # ------------------------------------------------------------------
    # Local change scoring (no API calls)
    # ------------------------------------------------------------------

    def score_frame_pair_mock(self, frame1: Frame, frame2: Frame) -> float:
        """Deterministic fake score for testing (explicit opt-in only)."""
        # Score grows with the gap between frames so threshold logic is exercised
        time_diff = abs(frame2.timestamp - frame1.timestamp)
        return max(0.0, min(1.0, time_diff / 600))

    def score_all_frames(self, frames: list[Frame]) -> None:
        """Compute local change scores for all adjacent pairs missing one.

        Uses SSIM + histogram comparison - free and local, so it scales to
        fine-grained frame sampling without any API cost.
        """
        scores: dict[int, float] = {}
        for prev_frame, curr_frame in zip(frames, frames[1:], strict=False):
            if curr_frame.visual_change_score is not None:
                continue

            # Local scoring is free (no API), so use it even in mock mode
            score = self.detector.score_pair(prev_frame.file_path, curr_frame.file_path)
            if score is None:
                if self.use_mock:
                    score = self.score_frame_pair_mock(prev_frame, curr_frame)
                else:
                    logger.error(f"Could not score frames at {prev_frame.timestamp}s/{curr_frame.timestamp}s")
                    continue

            curr_frame.visual_change_score = score
            scores[curr_frame.id] = score
            logger.debug(f"Frame {curr_frame.timestamp}s: local change score {score:.2f}")

        if scores:
            self._save_scores(scores)

    # ------------------------------------------------------------------
    # Gemini boundary descriptions
    # ------------------------------------------------------------------

    def describe_frame_pair(self, frame1: Frame, frame2: Frame) -> str:
        """Describe the visual change between two boundary frames.

        Raises VisualAnalysisError if the API fails after retries; never
        substitutes fabricated descriptions.
        """
        if self.use_mock:
            return f"Mock description of scene change at {frame2.timestamp:.0f}s (no API call made)"

        try:
            with Image.open(frame1.file_path) as img1, Image.open(frame2.file_path) as img2:
                result = self.client.generate_structured(
                    [BOUNDARY_DESCRIPTION_PROMPT, img1, img2], FrameChangeDescription
                )
        except (GeminiError, OSError) as e:
            raise VisualAnalysisError(
                f"Failed to describe frames at {frame1.timestamp}s/{frame2.timestamp}s: {e}"
            ) from e
        return result.description

    def describe_boundaries(
        self,
        frames: list[Frame],
        threshold: float | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Describe scene changes at boundary frames using Gemini, in parallel.

        Only frames whose local change score crosses the threshold are sent to
        the API. Failed descriptions are skipped with an error logged - the
        boundary itself (from the local score) is unaffected.

        Returns the number of boundaries successfully described.
        """
        if threshold is None:
            threshold = config.visual_change_threshold

        pairs = [
            (prev_frame, curr_frame)
            for prev_frame, curr_frame in zip(frames, frames[1:], strict=False)
            if curr_frame.visual_change_score is not None
            and curr_frame.visual_change_score >= threshold
            and not curr_frame.visual_change_description
        ]
        if not pairs:
            return 0

        logger.info(f"Describing {len(pairs)} scene boundaries with Gemini ({self.max_workers} workers)")
        descriptions: dict[int, tuple[Frame, str]] = {}
        failures = 0

        # API calls run in parallel; database writes happen afterwards on this
        # thread because the Database session manager is not thread-safe.
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self.describe_frame_pair, prev_frame, curr_frame): curr_frame
                for prev_frame, curr_frame in pairs
            }
            for done, future in enumerate(as_completed(futures), 1):
                curr_frame = futures[future]
                try:
                    descriptions[curr_frame.id] = (curr_frame, future.result())
                except VisualAnalysisError as e:
                    failures += 1
                    logger.error(str(e))
                if on_progress:
                    on_progress(done, len(pairs))

        if descriptions:
            self._save_descriptions(
                {frame_id: description for frame_id, (_, description) in descriptions.items()}
            )

        for frame, description in descriptions.values():
            frame.visual_change_description = description
            logger.info(f"Boundary at {frame.timestamp}s: {description}")

        if failures:
            logger.error(f"{failures} of {len(pairs)} boundary descriptions failed")

        return len(descriptions)

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def analyze_all_frames(
        self,
        frames: list[Frame],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[tuple[Frame, float, str]]:
        """Score all frame pairs locally, then describe boundary frames with Gemini."""
        if len(frames) < 2:
            logger.warning("Need at least 2 frames for analysis")
            return []

        self.score_all_frames(frames)
        self.describe_boundaries(frames, on_progress=on_progress)

        return [
            (f, f.visual_change_score, f.visual_change_description or "")
            for f in frames[1:]
            if f.visual_change_score is not None
        ]

    def detect_scene_boundaries(self, frames: list[Frame], threshold: float | None = None) -> list[Frame]:
        """Detect scene boundaries based on local visual change scores."""
        if threshold is None:
            threshold = config.visual_change_threshold

        self.score_all_frames(frames)

        scene_boundaries = []
        for frame in frames[1:]:  # Skip first frame
            if frame.visual_change_score is not None and frame.visual_change_score >= threshold:
                scene_boundaries.append(frame)
                logger.info(f"Scene boundary at {frame.timestamp}s (score: {frame.visual_change_score:.2f})")

        return scene_boundaries

    # ------------------------------------------------------------------
    # Persistence and stats
    # ------------------------------------------------------------------

    def _save_scores(self, scores: dict[int, float]) -> None:
        """Persist local change scores in one database session."""
        with self.db as session:
            for frame_id, score in scores.items():
                db_frame = session.query(Frame).filter_by(id=frame_id).first()
                if db_frame:
                    db_frame.visual_change_score = score
            session.commit()

    def _save_descriptions(self, descriptions: dict[int, str]) -> None:
        """Persist boundary descriptions in one database session."""
        with self.db as session:
            for frame_id, description in descriptions.items():
                db_frame = session.query(Frame).filter_by(id=frame_id).first()
                if db_frame:
                    db_frame.visual_change_description = description
            session.commit()

    def get_visual_summary(self, frames: list[Frame]) -> dict[str, Any]:
        """Get summary statistics of visual changes."""
        scores = [f.visual_change_score for f in frames if f.visual_change_score is not None]

        if not scores:
            return {
                "total_frames": len(frames),
                "analyzed_frames": 0,
                "average_change": 0,
                "max_change": 0,
                "min_change": 0,
                "scene_changes": 0,
            }

        scene_changes = sum(1 for s in scores if s >= config.visual_change_threshold)

        return {
            "total_frames": len(frames),
            "analyzed_frames": len(scores),
            "average_change": sum(scores) / len(scores),
            "max_change": max(scores),
            "min_change": min(scores),
            "scene_changes": scene_changes,
        }
