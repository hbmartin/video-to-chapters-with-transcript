"""Transcript generation module using AssemblyAI."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import assemblyai as aai
from loguru import logger

from .config import config
from .models import Database, Transcript, Video

# Rough speaking-rate estimate used when word-level timing is unavailable
WORDS_PER_SECOND = 3.0
TRANSCRIPT_OPTIONAL_FIELDS = ("error", "text", "words", "utterances", "chapters")


class TranscriptionTimeoutError(Exception):
    """Raised when AssemblyAI transcription exceeds the app-level deadline."""


class TranscriptSegment:
    """Represents a segment of transcript with timing."""

    def __init__(self, text: str, start_time: float, end_time: float):
        """Initialize transcript segment."""
        self.text = text
        self.start_time = start_time
        self.end_time = end_time

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {"text": self.text, "start_time": self.start_time, "end_time": self.end_time}


class TranscriptGenerator:
    """Generate transcripts from video audio using AssemblyAI."""

    def __init__(self, database: Database, use_mock: bool | None = None):
        """Initialize transcript generator.

        Args:
            database: Database handle.
            use_mock: Explicitly generate fake transcripts instead of calling
                AssemblyAI. Defaults to config.mock_mode. Never enabled implicitly.
        """
        self.db = database
        self.use_mock = config.mock_mode if use_mock is None else use_mock
        self.api_key = config.assemblyai_api_key
        self.assemblyai_client: aai.Client | None = None
        self.assemblyai_polling_interval_seconds = aai.Settings().polling_interval
        self.transcriber: aai.Transcriber | None = None

        if not self.use_mock:
            if self.api_key:
                settings = aai.Settings(
                    api_key=self.api_key,
                    http_timeout=config.assemblyai_transcription_timeout_seconds,
                    sync_http_timeout=config.assemblyai_transcription_timeout_seconds,
                )
                self.assemblyai_polling_interval_seconds = settings.polling_interval
                self.assemblyai_client = aai.Client(settings=settings)
                self.transcriber = aai.Transcriber(client=self.assemblyai_client)
            else:
                logger.warning(
                    "ASSEMBLYAI_API_KEY is not configured; transcript generation will fail. "
                    "Set the key or run with --mock."
                )

    def extract_audio(self, video_path: Path) -> Path | None:
        """Extract audio from video file using ffmpeg.

        Writes to a unique temporary file so concurrent runs don't clobber
        each other. The caller is responsible for deleting the file.
        """
        fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix=f"{video_path.stem}_audio_")
        os.close(fd)
        audio_path = Path(tmp_name)

        cmd = [
            "ffmpeg",
            "-i",
            str(video_path),
            "-vn",  # No video
            "-acodec",
            "pcm_s16le",  # PCM codec
            "-ar",
            "16000",  # Sample rate
            "-ac",
            "1",  # Mono
            "-y",  # Overwrite output
            str(audio_path),
        ]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info(f"Audio extracted to: {audio_path}")
            return audio_path
        except subprocess.CalledProcessError as e:
            stderr_tail = (e.stderr or "").strip().splitlines()[-3:]
            logger.error(f"Error extracting audio: {e}: {' | '.join(stderr_tail)}")
            audio_path.unlink(missing_ok=True)
            return None
        except FileNotFoundError:
            logger.error("ffmpeg not found - install ffmpeg and make sure it is on your PATH")
            audio_path.unlink(missing_ok=True)
            return None

    def _transcribe_with_timeout(
        self, audio_path: Path, config_aai: aai.TranscriptionConfig
    ) -> aai.Transcript:
        """Submit an AssemblyAI job and poll it with a total app deadline."""
        if not self.transcriber:
            raise RuntimeError("AssemblyAI transcriber is not configured")

        timeout_seconds = config.assemblyai_transcription_timeout_seconds
        deadline = time.monotonic() + timeout_seconds
        transcript = self.transcriber.submit(str(audio_path), config=config_aai)

        return self._wait_for_transcript(transcript, deadline, timeout_seconds)

    def _wait_for_transcript(
        self, transcript: aai.Transcript, deadline: float, timeout_seconds: float
    ) -> aai.Transcript:
        """Poll transcript status without leaving unbounded SDK work running."""
        terminal_statuses = (aai.TranscriptStatus.completed, aai.TranscriptStatus.error)
        while transcript.status not in terminal_statuses:
            remaining_seconds = self._remaining_transcription_seconds(deadline, timeout_seconds)
            polling_interval = self.assemblyai_polling_interval_seconds
            time.sleep(min(polling_interval, remaining_seconds))
            remaining_seconds = self._remaining_transcription_seconds(deadline, timeout_seconds)
            transcript = self._refresh_transcript(transcript, timeout_seconds=remaining_seconds)

        return transcript

    def _remaining_transcription_seconds(self, deadline: float, timeout_seconds: float) -> float:
        remaining_seconds = deadline - time.monotonic()
        if remaining_seconds <= 0:
            raise TranscriptionTimeoutError(
                f"AssemblyAI transcription exceeded {timeout_seconds:.0f}s timeout"
            )
        return remaining_seconds

    def _refresh_transcript(self, transcript: aai.Transcript, timeout_seconds: float) -> Any:
        if not self.assemblyai_client:
            raise RuntimeError("AssemblyAI client is not configured")

        if not transcript.id:
            raise RuntimeError("AssemblyAI transcript ID is missing")

        response = self.assemblyai_client.http_client.get(
            f"/v2/transcript/{transcript.id}",
            timeout=timeout_seconds,
        )
        if response.status_code != 200:
            raise aai.TranscriptError(
                f"failed to retrieve transcript {transcript.id}: {self._assemblyai_error_message(response)}",
                response.status_code,
            )

        transcript_data = response.json()
        for field in TRANSCRIPT_OPTIONAL_FIELDS:
            transcript_data.setdefault(field, None)

        return self._object_from_json(transcript_data)

    def _assemblyai_error_message(self, response: Any) -> str:
        try:
            return response.json()["error"]
        except Exception:
            return getattr(response, "text", "")

    def _object_from_json(self, value: Any) -> Any:
        if isinstance(value, dict):
            return SimpleNamespace(**{key: self._object_from_json(item) for key, item in value.items()})
        if isinstance(value, list):
            return [self._object_from_json(item) for item in value]
        return value

    def generate_transcript_mock(self, video_id: int) -> Transcript | None:
        """Generate mock transcript for testing (when API is not available)."""
        logger.warning("Using mock transcript generation (API not called)")

        # Get video details within session context
        with self.db as session:
            video_fresh = session.query(Video).filter_by(id=video_id).first()
            if not video_fresh:
                logger.error("Could not find video in database")
                return None
            video_id = video_fresh.id
            duration = video_fresh.duration or 300  # Default to 5 minutes

        # Create mock transcript data
        segments = []

        # Generate mock segments every 30 seconds, alternating speakers
        for i in range(0, int(duration), 30):
            segments.append(
                {
                    "text": f"This is mock transcript segment {i // 30 + 1}. Content would appear here.",
                    "start": i * 1000,  # Convert to milliseconds
                    "end": min((i + 30) * 1000, duration * 1000),
                    "speaker": "A" if (i // 30) % 2 == 0 else "B",
                }
            )

        transcript_data = {
            "text": " ".join(seg["text"] for seg in segments),
            "words": segments,
            "utterances": segments,
            "auto_chapters": [],
        }

        # Save transcript to file
        config.transcripts_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = config.transcripts_dir / f"{video_id}_transcript.json"
        with open(transcript_path, "w") as f:
            json.dump(transcript_data, f, indent=2)

        # Save to database
        with self.db as session:
            transcript = Transcript(
                video_id=video_id,
                file_path=str(transcript_path),
                text=transcript_data["text"],
                assemblyai_id="mock-id",
            )
            session.add(transcript)
            session.commit()

            logger.success(f"Mock transcript saved to: {transcript_path}")
            return transcript

    def generate_transcript(self, video_or_id, auto_chapters: bool = False) -> Transcript | None:
        """Generate transcript for video using AssemblyAI.

        Args:
            video_or_id: Video instance or ID.
            auto_chapters: Also request AssemblyAI's built-in chapter
                detection; the chapters are stored in the transcript JSON.
        """
        # Get video ID
        if isinstance(video_or_id, int):
            video_id = video_or_id
            with self.db as session:
                video = session.query(Video).filter_by(id=video_id).first()
                if not video:
                    logger.error(f"Video with ID {video_id} not found")
                    return None
        else:
            # It's a video object - get fresh instance
            with self.db as session:
                video = session.query(Video).filter_by(id=video_or_id.id).first()
                if not video:
                    logger.error("Could not find video in database")
                    return None
                video_id = video.id

        # Check if transcript already exists
        with self.db as session:
            existing = session.query(Transcript).filter_by(video_id=video_id).first()
            if existing:
                logger.info(f"Transcript already exists for video {video_id}")
                return existing

        # Fake transcript only on explicit opt-in
        if self.use_mock:
            return self.generate_transcript_mock(video_id)

        if not self.transcriber:
            logger.error(
                "Cannot generate transcript: ASSEMBLYAI_API_KEY is not configured. "
                "Set the key or run with --mock."
            )
            return None

        # Extract audio from video
        # Get fresh video instance for file path
        with self.db as session:
            video = session.query(Video).filter_by(id=video_id).first()
            video_path = Path(video.file_path)

        audio_path = self.extract_audio(video_path)
        if not audio_path:
            return None

        try:
            logger.info("Uploading audio to AssemblyAI...")

            # Configure transcription
            config_aai = aai.TranscriptionConfig(
                speaker_labels=True,
                punctuate=True,
                format_text=True,
                language_detection=True,
                auto_chapters=auto_chapters,
            )

            # submit() starts the job; local polling enforces the app-level deadline.
            transcript_response = self._transcribe_with_timeout(audio_path, config_aai)

            if transcript_response.status == aai.TranscriptStatus.error:
                logger.error(f"Transcription failed: {transcript_response.error}")
                return None

            # Save transcript data
            transcript_data = {
                "text": transcript_response.text,
                "words": [
                    {"text": word.text, "start": word.start, "end": word.end, "confidence": word.confidence}
                    for word in (transcript_response.words or [])
                ],
                "utterances": [
                    {
                        "text": utterance.text,
                        "start": utterance.start,
                        "end": utterance.end,
                        "speaker": utterance.speaker,
                    }
                    for utterance in (transcript_response.utterances or [])
                ],
                "auto_chapters": [
                    {
                        "headline": chapter.headline,
                        "summary": chapter.summary,
                        "gist": chapter.gist,
                        "start": chapter.start,
                        "end": chapter.end,
                    }
                    for chapter in (transcript_response.chapters or [])
                ],
            }

            # Save to file
            config.transcripts_dir.mkdir(parents=True, exist_ok=True)
            transcript_path = config.transcripts_dir / f"{video_id}_transcript.json"
            with open(transcript_path, "w") as f:
                json.dump(transcript_data, f, indent=2)

            # Save to database
            with self.db as session:
                transcript = Transcript(
                    video_id=video_id,
                    file_path=str(transcript_path),
                    text=transcript_response.text,
                    assemblyai_id=transcript_response.id,
                )
                session.add(transcript)
                session.commit()

            logger.success(f"Transcript generated and saved to: {transcript_path}")
            return transcript

        except Exception as e:
            logger.error(f"Error generating transcript: {e}")
            return None
        finally:
            # Clean up temporary audio file
            if audio_path and audio_path.exists():
                audio_path.unlink()

    def get_transcript_segments(
        self, transcript: Transcript, interval_seconds: int = 120
    ) -> list[TranscriptSegment]:
        """Get transcript segments at specified intervals."""
        # Load transcript data
        with open(transcript.file_path) as f:
            data = json.load(f)

        segments = []
        words = data.get("words", [])

        if not words:
            # No word-level timing: split the text into fixed-size chunks and
            # estimate timing from an average speaking rate
            text = data.get("text", "")
            words_list = text.split()
            if not words_list:
                return []

            words_per_segment = max(1, int(interval_seconds * WORDS_PER_SECOND))

            for i in range(0, len(words_list), words_per_segment):
                chunk = words_list[i : i + words_per_segment]
                segment_text = " ".join(chunk)
                start_time = i / WORDS_PER_SECOND
                end_time = (i + len(chunk)) / WORDS_PER_SECOND
                segments.append(TranscriptSegment(segment_text, start_time, end_time))
        else:
            # Group words into segments based on timing
            current_segment_words = []
            segment_start = None

            for word in words:
                word_start = word.get("start", 0) / 1000  # Convert from ms to seconds
                if segment_start is None:
                    segment_start = word_start

                # Check if we should start a new segment
                if word_start >= segment_start + interval_seconds and current_segment_words:
                    # Save current segment
                    segment_text = " ".join(w.get("text", "") for w in current_segment_words)
                    segment_end = current_segment_words[-1].get("end", 0) / 1000
                    segments.append(TranscriptSegment(segment_text, segment_start, segment_end))

                    # Start new segment
                    current_segment_words = []
                    segment_start = word_start

                current_segment_words.append(word)

            # Add final segment
            if current_segment_words:
                segment_text = " ".join(w.get("text", "") for w in current_segment_words)
                segment_end = current_segment_words[-1].get("end", 0) / 1000
                segments.append(TranscriptSegment(segment_text, segment_start or 0, segment_end))

        return segments

    def get_transcript_at_time(self, transcript: Transcript, start_time: float, end_time: float) -> str:
        """Get transcript text for a specific time range."""
        with open(transcript.file_path) as f:
            data = json.load(f)

        words = data.get("words", [])
        if not words:
            utterance_text = []
            for utterance in data.get("utterances", []):
                utt_start = utterance.get("start", 0) / 1000
                utt_end = utterance.get("end", 0) / 1000
                if utt_start < end_time and utt_end > start_time:
                    utterance_text.append(utterance.get("text", ""))

            if utterance_text:
                return " ".join(utterance_text)

            return data.get("text", "")[:500]  # Return portion of full text if no timing data

        # Filter words within time range
        relevant_words = []
        for word in words:
            word_start = word.get("start", 0) / 1000  # Convert to seconds
            word_end = word.get("end", 0) / 1000

            if word_start >= start_time and word_end <= end_time:
                relevant_words.append(word.get("text", ""))
            elif word_start < end_time and word_end > start_time:
                # Partially within range
                relevant_words.append(word.get("text", ""))

        return " ".join(relevant_words)

    def get_speaker_transcript_at_time(
        self, transcript: Transcript, start_time: float, end_time: float
    ) -> str:
        """Get speaker-labeled transcript text for a time range.

        Uses the diarized utterances that AssemblyAI already produced
        (speaker_labels=True). Returns an empty string if no utterances
        overlap the range, so callers can fall back to the plain text.
        """
        with open(transcript.file_path) as f:
            data = json.load(f)

        lines = []
        for utterance in data.get("utterances", []):
            utt_start = utterance.get("start", 0) / 1000
            utt_end = utterance.get("end", 0) / 1000
            speaker = utterance.get("speaker")
            if speaker is None:
                continue
            if utt_start < end_time and utt_end > start_time:
                lines.append(f"Speaker {speaker}: {utterance.get('text', '')}")

        return "\n".join(lines)

    def get_auto_chapters(self, transcript: Transcript) -> list[dict[str, Any]]:
        """Get AssemblyAI auto-detected chapters stored with the transcript."""
        with open(transcript.file_path) as f:
            data = json.load(f)
        return data.get("auto_chapters", [])
