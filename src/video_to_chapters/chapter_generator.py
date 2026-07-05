"""Chapter generation module that combines visual and transcript analysis."""

from loguru import logger

from .config import config
from .gemini import ChapterSummary, GeminiClient, GeminiError
from .models import Chapter, Database, Frame, Transcript, Video
from .transcript_generator import TranscriptGenerator

# Cached (title, summary, transcript_segment) keyed by (start_time, end_time)
SummaryCache = dict[tuple, tuple]


def _cache_key(start_time: float, end_time: float) -> tuple:
    """Cache key for a chapter's time range, tolerant of float noise."""
    return (round(start_time, 3), round(end_time, 3))


def _append_video_end(chapter_starts: list[float], video_duration: float) -> None:
    """Append the true video end when it is after the final chapter start."""
    if video_duration > chapter_starts[-1]:
        chapter_starts.append(float(video_duration))


def _fixed_interval_starts(video_duration: float, interval_seconds: int) -> list[float]:
    """Return fixed chapter start/end boundaries, including short video tails."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than 0")

    chapter_starts = [0.0]
    if video_duration <= 0:
        return chapter_starts

    next_start = interval_seconds
    while next_start < video_duration:
        chapter_starts.append(float(next_start))
        next_start += interval_seconds

    _append_video_end(chapter_starts, video_duration)
    return chapter_starts


class ChapterGenerator:
    """Generate chapters based on visual changes and transcripts."""

    def __init__(self, database: Database, use_mock: bool | None = None):
        """Initialize chapter generator.

        Args:
            database: Database handle.
            use_mock: Explicitly use fake summaries instead of calling Gemini.
                Defaults to config.mock_mode. Never enabled implicitly.
        """
        self.db = database
        self.use_mock = config.mock_mode if use_mock is None else use_mock
        self.transcript_gen = TranscriptGenerator(database, use_mock=self.use_mock)
        self.client: GeminiClient | None = None
        if not self.use_mock:
            self.client = GeminiClient()

    def create_chapter_mock(
        self, video_id: int, chapter_number: int, start_time: float, end_time: float, transcript_text: str
    ) -> Chapter:
        """Create mock chapter for testing."""
        # Generate mock title and summary
        title = f"Chapter {chapter_number}: Scene at {int(start_time // 60)}:{int(start_time % 60):02d}"
        summary = (
            f"This chapter covers content from {start_time:.0f}s to {end_time:.0f}s. "
            f"{transcript_text[:100]}..."
        )

        return Chapter(
            video_id=video_id,
            chapter_number=chapter_number,
            start_time=start_time,
            end_time=end_time,
            title=title,
            summary=summary,
            transcript_segment=transcript_text,
        )

    def generate_chapter_summary(
        self, transcript_text: str, visual_description: str, chapter_number: int
    ) -> dict[str, str]:
        """Generate chapter title and summary using AI.

        Raises GeminiError if the API fails after retries.
        """
        if self.use_mock:
            return {"title": f"Chapter {chapter_number}", "summary": transcript_text[:200] + "..."}

        prompt = f"""
        Based on the following transcript and visual information from a video chapter,
        generate a concise title and summary.

        The transcript may include speaker labels (Speaker A, Speaker B, ...).
        If distinct speakers are present, reflect who is speaking in the title
        or summary where it helps (e.g. interviews, panels).

        Visual Context: {visual_description}

        Transcript:
        {transcript_text[:1500]}
        """

        result = self.client.generate_structured([prompt], ChapterSummary)
        return {"title": result.title[:60], "summary": result.summary}

    def _build_chapter(
        self,
        video_id: int,
        chapter_number: int,
        start_time: float,
        end_time: float,
        transcript_text: str,
        visual_desc: str,
        summary_cache: SummaryCache | None = None,
    ) -> Chapter:
        """Build a single chapter.

        Reuses a cached AI summary when this exact time range was already
        summarized (e.g. on regenerate with a different threshold), and falls
        back to a plain transcript excerpt on API failure.
        """
        if summary_cache:
            cached = summary_cache.get(_cache_key(start_time, end_time))
            if cached:
                title, summary, transcript_segment = cached
                logger.debug(
                    f"Reusing cached summary for chapter {chapter_number} ({start_time:.0f}s-{end_time:.0f}s)"
                )
                return Chapter(
                    video_id=video_id,
                    chapter_number=chapter_number,
                    start_time=start_time,
                    end_time=end_time,
                    title=title,
                    summary=summary,
                    transcript_segment=transcript_segment,
                )

        if not self.use_mock and transcript_text:
            try:
                summary_data = self.generate_chapter_summary(transcript_text, visual_desc, chapter_number)
                return Chapter(
                    video_id=video_id,
                    chapter_number=chapter_number,
                    start_time=start_time,
                    end_time=end_time,
                    title=summary_data["title"],
                    summary=summary_data["summary"],
                    transcript_segment=transcript_text[:500],
                )
            except GeminiError as e:
                logger.error(
                    f"AI summary failed for chapter {chapter_number}, using transcript excerpt instead: {e}"
                )
        return self.create_chapter_mock(video_id, chapter_number, start_time, end_time, transcript_text)

    def generate_chapters_from_boundaries(
        self,
        video: Video,
        scene_boundaries: list[Frame],
        transcript: Transcript,
        summary_cache: SummaryCache | None = None,
    ) -> list[Chapter]:
        """Generate chapters based on scene boundaries."""
        chapters = []

        # Get all frames for time reference
        with self.db as session:
            all_frames = session.query(Frame).filter_by(video_id=video.id).order_by(Frame.timestamp).all()

        if not all_frames:
            logger.warning("No frames found for video")
            return chapters

        # Create chapter boundaries
        chapter_starts = [0.0]  # Start with beginning of video
        video_duration = video.duration or (all_frames[-1].timestamp + config.frame_interval_seconds)
        for frame in scene_boundaries:
            if chapter_starts[-1] < frame.timestamp < video_duration:
                chapter_starts.append(float(frame.timestamp))
        _append_video_end(chapter_starts, video_duration)

        logger.info(f"Creating {len(chapter_starts) - 1} chapters")

        # Generate each chapter
        for i in range(len(chapter_starts) - 1):
            start_time = chapter_starts[i]
            end_time = chapter_starts[i + 1]
            chapter_number = i + 1

            # Prefer the speaker-labeled transcript (diarization is already
            # paid for); fall back to plain text when unavailable
            transcript_text = self.transcript_gen.get_speaker_transcript_at_time(
                transcript, start_time, end_time
            ) or self.transcript_gen.get_transcript_at_time(transcript, start_time, end_time)

            # Get visual description from nearest frame
            visual_desc = ""
            for frame in all_frames:
                if start_time <= frame.timestamp <= end_time and frame.visual_change_description:
                    visual_desc = frame.visual_change_description
                    break

            chapter = self._build_chapter(
                video.id, chapter_number, start_time, end_time, transcript_text, visual_desc, summary_cache
            )
            chapters.append(chapter)
            logger.info(f"Chapter {chapter_number}: {chapter.title} ({chapter.timestamp_formatted})")

        # Save chapters to database
        with self.db as session:
            for chapter in chapters:
                session.add(chapter)
            session.commit()

        return chapters

    def generate_chapters_fixed_interval(
        self,
        video: Video,
        transcript: Transcript,
        interval_seconds: int = 300,
        summary_cache: SummaryCache | None = None,
    ) -> list[Chapter]:
        """Generate chapters at fixed time intervals."""
        chapters = []
        video_duration = video.duration or 600  # Default 10 min

        chapter_starts = _fixed_interval_starts(video_duration, interval_seconds)

        for i in range(len(chapter_starts) - 1):
            start_time = chapter_starts[i]
            end_time = chapter_starts[i + 1]
            chapter_number = i + 1

            # Prefer speaker-labeled transcript when available
            transcript_text = self.transcript_gen.get_speaker_transcript_at_time(
                transcript, start_time, end_time
            ) or self.transcript_gen.get_transcript_at_time(transcript, start_time, end_time)

            chapter = self._build_chapter(
                video.id,
                chapter_number,
                start_time,
                end_time,
                transcript_text,
                "",
                summary_cache,
            )
            chapters.append(chapter)

        # Save to database
        with self.db as session:
            for chapter in chapters:
                session.add(chapter)
            session.commit()

        return chapters

    def generate_chapters_from_assemblyai(self, video: Video, transcript: Transcript) -> list[Chapter]:
        """Create chapters from AssemblyAI's built-in auto_chapters output.

        A baseline/comparison mode: no Gemini calls, the chapter boundaries,
        headlines and summaries come straight from AssemblyAI (requires the
        transcript to have been generated with auto_chapters=True).
        """
        auto_chapters = self.transcript_gen.get_auto_chapters(transcript)
        if not auto_chapters:
            logger.warning(
                "Transcript has no auto-chapters. Re-run transcription with "
                "auto_chapters enabled to use this mode."
            )
            return []

        chapters = [
            Chapter(
                video_id=video.id,
                chapter_number=i,
                start_time=ac.get("start", 0) / 1000,
                end_time=ac.get("end", 0) / 1000,
                title=(ac.get("headline") or ac.get("gist") or f"Chapter {i}")[:60],
                summary=ac.get("summary") or "",
                transcript_segment=None,
            )
            for i, ac in enumerate(auto_chapters, 1)
        ]

        with self.db as session:
            for chapter in chapters:
                session.add(chapter)
            session.commit()

        logger.success(f"Created {len(chapters)} chapters from AssemblyAI auto-chapters")
        return chapters

    def get_chapters_for_video(self, video_id: int) -> list[Chapter]:
        """Get all chapters for a video."""
        with self.db as session:
            return session.query(Chapter).filter_by(video_id=video_id).order_by(Chapter.chapter_number).all()

    def regenerate_chapters(self, video_id: int, threshold: float | None = None) -> list[Chapter]:
        """Regenerate chapters with a different threshold.

        AI summaries of existing chapters are cached by time range, so
        chapters whose boundaries are unchanged reuse them instead of
        re-calling Gemini.
        """
        # Snapshot existing summaries before deleting so unchanged
        # boundaries don't pay for a new API call
        summary_cache: SummaryCache = {}
        with self.db as session:
            for existing in session.query(Chapter).filter_by(video_id=video_id).all():
                if existing.end_time is not None:
                    summary_cache[_cache_key(existing.start_time, existing.end_time)] = (
                        existing.title,
                        existing.summary,
                        existing.transcript_segment,
                    )

        # Delete existing chapters
        with self.db as session:
            session.query(Chapter).filter_by(video_id=video_id).delete()
            session.commit()

        # Get video, frames, and transcript
        with self.db as session:
            video = session.query(Video).filter_by(id=video_id).first()
            if not video:
                logger.error(f"Video {video_id} not found")
                return []

            frames = session.query(Frame).filter_by(video_id=video_id).order_by(Frame.timestamp).all()

            transcript = session.query(Transcript).filter_by(video_id=video_id).first()

        if not frames:
            logger.warning("No frames found, cannot generate chapters")
            return []

        if not transcript:
            logger.warning("No transcript found, generating without transcript")

        # Find scene boundaries with new threshold
        if threshold is None:
            threshold = config.visual_change_threshold

        scene_boundaries = [
            f for f in frames[1:] if f.visual_change_score is not None and f.visual_change_score >= threshold
        ]

        logger.info(f"Found {len(scene_boundaries)} scene boundaries with threshold {threshold}")

        # Generate chapters
        if scene_boundaries and transcript:
            return self.generate_chapters_from_boundaries(video, scene_boundaries, transcript, summary_cache)
        elif transcript:
            # Fall back to fixed intervals
            logger.info("No scene boundaries found, using fixed intervals")
            return self.generate_chapters_fixed_interval(video, transcript, summary_cache=summary_cache)
        else:
            logger.warning("Cannot generate chapters without transcript")
            return []
