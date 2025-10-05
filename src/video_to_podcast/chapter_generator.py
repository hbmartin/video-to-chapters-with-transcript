"""Chapter generation module that combines visual and transcript analysis."""

from typing import List, Optional, Dict, Any
import google.generativeai as genai
from loguru import logger
from .models import Video, Chapter, Frame, Transcript, Database
from .config import config
from .transcript_generator import TranscriptGenerator


class ChapterGenerator:
    """Generate chapters based on visual changes and transcripts."""

    def __init__(self, database: Database):
        """Initialize chapter generator."""
        self.db = database
        self.api_key = config.gemini_api_key
        self.transcript_gen = TranscriptGenerator(database)

        # Initialize Gemini for summaries
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            self.model = None
            logger.warning("Gemini API key not configured")

    def create_chapter_mock(
        self,
        video_id: int,
        chapter_number: int,
        start_time: float,
        end_time: float,
        transcript_text: str
    ) -> Chapter:
        """Create mock chapter for testing."""
        # Generate mock title and summary
        title = f"Chapter {chapter_number}: Scene at {int(start_time//60)}:{int(start_time%60):02d}"
        summary = f"This chapter covers content from {start_time:.0f}s to {end_time:.0f}s. {transcript_text[:100]}..."

        return Chapter(
            video_id=video_id,
            chapter_number=chapter_number,
            start_time=start_time,
            end_time=end_time,
            title=title,
            summary=summary,
            transcript_segment=transcript_text
        )

    def generate_chapter_summary(
        self,
        transcript_text: str,
        visual_description: str,
        chapter_number: int
    ) -> Dict[str, str]:
        """Generate chapter title and summary using AI."""
        if not self.model:
            # Mock response
            return {
                'title': f"Chapter {chapter_number}",
                'summary': transcript_text[:200] + "..."
            }

        try:
            prompt = f"""
            Based on the following transcript and visual information from a video chapter,
            generate a concise title and summary.

            Visual Context: {visual_description}

            Transcript:
            {transcript_text[:1500]}  # Limit to avoid token issues

            Please provide:
            TITLE: [Concise, descriptive title max 60 chars]
            SUMMARY: [2-3 sentence summary highlighting key points]

            Format your response exactly as shown above.
            """

            response = self.model.generate_content(prompt)
            response_text = response.text

            # Parse response
            title = f"Chapter {chapter_number}"
            summary = "Chapter summary"

            for line in response_text.split('\n'):
                if line.startswith('TITLE:'):
                    title = line.split(':', 1)[1].strip()[:60]
                elif line.startswith('SUMMARY:'):
                    summary = line.split(':', 1)[1].strip()

            return {'title': title, 'summary': summary}

        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return {
                'title': f"Chapter {chapter_number}",
                'summary': transcript_text[:200] + "..."
            }

    def generate_chapters_from_boundaries(
        self,
        video: Video,
        scene_boundaries: List[Frame],
        transcript: Transcript
    ) -> List[Chapter]:
        """Generate chapters based on scene boundaries."""
        chapters = []

        # Get all frames for time reference
        with self.db as session:
            all_frames = session.query(Frame).filter_by(
                video_id=video.id
            ).order_by(Frame.timestamp).all()

        if not all_frames:
            logger.warning("No frames found for video")
            return chapters

        # Create chapter boundaries
        chapter_starts = [0.0]  # Start with beginning of video
        chapter_starts.extend([f.timestamp for f in scene_boundaries])

        # Add video end if not already included
        video_duration = video.duration or (all_frames[-1].timestamp + config.frame_interval_seconds)
        if chapter_starts[-1] < video_duration - 30:
            chapter_starts.append(video_duration)

        logger.info(f"Creating {len(chapter_starts)-1} chapters")

        # Generate each chapter
        for i in range(len(chapter_starts) - 1):
            start_time = chapter_starts[i]
            end_time = chapter_starts[i + 1]
            chapter_number = i + 1

            # Get transcript for this time range
            transcript_text = self.transcript_gen.get_transcript_at_time(
                transcript, start_time, end_time
            )

            # Get visual description from nearest frame
            visual_desc = ""
            for frame in all_frames:
                if frame.timestamp >= start_time and frame.timestamp <= end_time:
                    if frame.visual_change_description:
                        visual_desc = frame.visual_change_description
                        break

            # Generate or mock chapter content
            if self.model and transcript_text:
                summary_data = self.generate_chapter_summary(
                    transcript_text, visual_desc, chapter_number
                )
                chapter = Chapter(
                    video_id=video.id,
                    chapter_number=chapter_number,
                    start_time=start_time,
                    end_time=end_time,
                    title=summary_data['title'],
                    summary=summary_data['summary'],
                    transcript_segment=transcript_text[:500]  # Store portion
                )
            else:
                chapter = self.create_chapter_mock(
                    video.id, chapter_number, start_time, end_time, transcript_text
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
        interval_seconds: int = 300
    ) -> List[Chapter]:
        """Generate chapters at fixed time intervals."""
        chapters = []
        video_duration = video.duration or 600  # Default 10 min

        chapter_starts = list(range(0, int(video_duration), interval_seconds))
        if chapter_starts[-1] < video_duration - 30:
            chapter_starts.append(video_duration)

        for i in range(len(chapter_starts) - 1):
            start_time = chapter_starts[i]
            end_time = chapter_starts[i + 1] if i < len(chapter_starts) - 1 else video_duration
            chapter_number = i + 1

            # Get transcript
            transcript_text = self.transcript_gen.get_transcript_at_time(
                transcript, start_time, end_time
            )

            chapter = self.create_chapter_mock(
                video.id, chapter_number, start_time, end_time, transcript_text
            )
            chapters.append(chapter)

        # Save to database
        with self.db as session:
            for chapter in chapters:
                session.add(chapter)
            session.commit()

        return chapters

    def get_chapters_for_video(self, video_id: int) -> List[Chapter]:
        """Get all chapters for a video."""
        with self.db as session:
            return session.query(Chapter).filter_by(
                video_id=video_id
            ).order_by(Chapter.chapter_number).all()

    def regenerate_chapters(
        self,
        video_id: int,
        threshold: Optional[float] = None
    ) -> List[Chapter]:
        """Regenerate chapters with a different threshold."""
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

            frames = session.query(Frame).filter_by(
                video_id=video_id
            ).order_by(Frame.timestamp).all()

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
            f for f in frames[1:]
            if f.visual_change_score and f.visual_change_score >= threshold
        ]

        logger.info(f"Found {len(scene_boundaries)} scene boundaries with threshold {threshold}")

        # Generate chapters
        if scene_boundaries and transcript:
            return self.generate_chapters_from_boundaries(video, scene_boundaries, transcript)
        elif transcript:
            # Fall back to fixed intervals
            logger.info("No scene boundaries found, using fixed intervals")
            return self.generate_chapters_fixed_interval(video, transcript)
        else:
            logger.warning("Cannot generate chapters without transcript")
            return []