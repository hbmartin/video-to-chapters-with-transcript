"""Tests for chapter generator."""

from unittest.mock import MagicMock, Mock

import pytest

from src.video_to_chapters.chapter_generator import ChapterGenerator, _fixed_interval_starts
from src.video_to_chapters.gemini import ChapterSummary
from src.video_to_chapters.models import Chapter, Database, Frame, Transcript, Video


@pytest.fixture
def mock_database():
    """Create mock database."""
    db = Mock(spec=Database)
    mock_session = MagicMock()
    db.__enter__ = Mock(return_value=mock_session)
    db.__exit__ = Mock(return_value=None)
    db.get_session = Mock(return_value=mock_session)
    return db


@pytest.fixture
def chapter_gen(mock_database):
    """Create chapter generator with mock database (explicit mock mode)."""
    return ChapterGenerator(mock_database, use_mock=True)


def test_create_chapter_mock(chapter_gen):
    """Test mock chapter creation."""
    chapter = chapter_gen.create_chapter_mock(
        video_id=1,
        chapter_number=1,
        start_time=0,
        end_time=120,
        transcript_text="This is test transcript content for the chapter.",
    )

    assert chapter.video_id == 1
    assert chapter.chapter_number == 1
    assert chapter.start_time == 0
    assert chapter.end_time == 120
    assert "Chapter 1" in chapter.title
    assert "This is test transcript" in chapter.summary
    assert chapter.transcript_segment == "This is test transcript content for the chapter."


def test_generate_chapter_summary_mock(chapter_gen):
    """Test mock summary generation."""
    result = chapter_gen.generate_chapter_summary(
        transcript_text="Test transcript", visual_description="Scene change", chapter_number=5
    )

    assert result["title"] == "Chapter 5"
    assert "Test transcript" in result["summary"]


def test_generate_chapter_summary_with_api(chapter_gen):
    """Test summary generation with mocked Gemini client."""
    chapter_gen.use_mock = False
    chapter_gen.client = MagicMock()
    chapter_gen.client.generate_structured.return_value = ChapterSummary(
        title="Introduction to Topic",
        summary="This chapter introduces the main concepts.",
    )

    result = chapter_gen.generate_chapter_summary(
        transcript_text="Welcome to our presentation about...",
        visual_description="Presenter on stage",
        chapter_number=1,
    )

    assert result["title"] == "Introduction to Topic"
    assert result["summary"] == "This chapter introduces the main concepts."


def test_generate_chapters_fixed_interval(chapter_gen):
    """Test fixed interval chapter generation."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=600)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")

    # Mock transcript generator methods
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")

    # Generate chapters every 5 minutes
    chapters = chapter_gen.generate_chapters_fixed_interval(video, transcript, interval_seconds=300)

    # Should create 2 chapters for 10-minute video
    assert len(chapters) == 2
    assert chapters[0].start_time == 0
    assert chapters[0].end_time == 300
    assert chapters[1].start_time == 300
    assert chapters[1].end_time == 600


@pytest.mark.parametrize("interval_seconds", [0, -1])
def test_fixed_interval_starts_rejects_non_positive_interval(interval_seconds):
    """Invalid intervals fail fast instead of hanging the boundary loop."""
    with pytest.raises(ValueError, match="interval_seconds"):
        _fixed_interval_starts(video_duration=600, interval_seconds=interval_seconds)


def test_generate_chapters_fixed_interval_keeps_short_video_tail(chapter_gen):
    """Sub-second videos still produce a 0-to-duration chapter."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=0.5)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")

    chapters = chapter_gen.generate_chapters_fixed_interval(video, transcript, interval_seconds=300)

    assert len(chapters) == 1
    assert chapters[0].start_time == 0
    assert chapters[0].end_time == 0.5


def test_generate_chapters_fixed_interval_includes_short_tail(chapter_gen):
    """The real video end is used even when the remaining tail is under 30 seconds."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=610)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")

    chapters = chapter_gen.generate_chapters_fixed_interval(video, transcript, interval_seconds=300)

    assert [chapter.start_time for chapter in chapters] == [0, 300, 600]
    assert chapters[-1].end_time == 610


def test_generate_chapters_fixed_interval_reuses_summary_cache(chapter_gen):
    """Fixed-interval regeneration should reuse unchanged summaries."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=300)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")
    chapter_gen.use_mock = False
    chapter_gen.client = MagicMock()
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")

    chapters = chapter_gen.generate_chapters_fixed_interval(
        video,
        transcript,
        interval_seconds=300,
        summary_cache={(0.0, 300.0): ("Cached", "Cached summary", "cached segment")},
    )

    assert len(chapters) == 1
    assert chapters[0].title == "Cached"
    chapter_gen.client.generate_structured.assert_not_called()


def test_generate_chapters_from_boundaries(chapter_gen):
    """Test chapter generation from scene boundaries."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=600)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")

    scene_boundaries = [
        Frame(
            id=2,
            video_id=1,
            timestamp=120,
            file_path="/tmp/frame2.jpg",
            visual_change_description="Scene change to outdoor",
        ),
        Frame(
            id=4,
            video_id=1,
            timestamp=360,
            file_path="/tmp/frame4.jpg",
            visual_change_description="New speaker appears",
        ),
    ]

    all_frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg"),
        Frame(
            id=2,
            video_id=1,
            timestamp=120,
            file_path="/tmp/frame2.jpg",
            visual_change_description="Scene change to outdoor",
        ),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg"),
        Frame(
            id=4,
            video_id=1,
            timestamp=360,
            file_path="/tmp/frame4.jpg",
            visual_change_description="New speaker appears",
        ),
        Frame(id=5, video_id=1, timestamp=480, file_path="/tmp/frame5.jpg"),
    ]

    # Mock database query
    mock_session = chapter_gen.db.__enter__.return_value
    mock_session.query().filter_by().order_by().all.return_value = all_frames

    # Mock transcript generator
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")

    chapters = chapter_gen.generate_chapters_from_boundaries(video, scene_boundaries, transcript)

    # Should create 3 chapters (0-120, 120-360, 360-600)
    assert len(chapters) == 3
    assert chapters[0].start_time == 0
    assert chapters[0].end_time == 120
    assert chapters[1].start_time == 120
    assert chapters[1].end_time == 360
    assert chapters[2].start_time == 360
    assert chapters[2].end_time == 600


def test_regenerate_chapters(chapter_gen):
    """Test regenerating chapters with new threshold."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=600)

    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg", visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg", visual_change_score=0.3),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg", visual_change_score=0.7),
        Frame(id=4, video_id=1, timestamp=360, file_path="/tmp/frame4.jpg", visual_change_score=0.4),
    ]

    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")

    # Mock database queries
    mock_session = chapter_gen.db.__enter__.return_value
    mock_session.query().filter_by().first.return_value = video
    mock_session.query().filter_by().order_by().all.return_value = frames
    mock_session.query().filter_by().delete.return_value = None

    # First query returns video
    video_query = MagicMock()
    video_query.filter_by().first.return_value = video

    # Second query returns frames
    frame_query = MagicMock()
    frame_query.filter_by().order_by().all.return_value = frames

    # Third query returns transcript
    transcript_query = MagicMock()
    transcript_query.filter_by().first.return_value = transcript

    # Snapshot query for the summary cache (no prior chapters)
    cache_query = MagicMock()
    cache_query.filter_by().all.return_value = []

    mock_session.query.side_effect = [
        cache_query,  # Snapshot existing summaries
        MagicMock(filter_by=MagicMock(return_value=MagicMock(delete=MagicMock()))),  # Delete chapters
        video_query,
        frame_query,
        transcript_query,
        frame_query,  # For generate_chapters_from_boundaries
    ]

    # Mock transcript generator
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")

    # Regenerate with threshold of 0.6
    chapters = chapter_gen.regenerate_chapters(video_id=1, threshold=0.6)

    # Should find 1 scene boundary (frame 3 with score 0.7)
    # This creates 2 chapters
    assert len(chapters) == 2


def test_regenerate_chapters_keeps_zero_score_boundary(chapter_gen):
    """Threshold 0.0 must include frames whose score is exactly 0.0."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=60)
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg", visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=30, file_path="/tmp/frame2.jpg", visual_change_score=0.0),
    ]
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="Full transcript")
    mock_session = chapter_gen.db.__enter__.return_value
    cache_query = MagicMock()
    cache_query.filter_by().all.return_value = []
    video_query = MagicMock()
    video_query.filter_by().first.return_value = video
    frame_query = MagicMock()
    frame_query.filter_by().order_by().all.return_value = frames
    transcript_query = MagicMock()
    transcript_query.filter_by().first.return_value = transcript
    mock_session.query.side_effect = [
        cache_query,
        MagicMock(filter_by=MagicMock(return_value=MagicMock(delete=MagicMock()))),
        video_query,
        frame_query,
        transcript_query,
        frame_query,
    ]
    chapter_gen.transcript_gen.get_transcript_at_time = Mock(return_value="Segment text")
    chapter_gen.transcript_gen.get_speaker_transcript_at_time = Mock(return_value="")

    chapters = chapter_gen.regenerate_chapters(video_id=1, threshold=0.0)

    assert len(chapters) == 2


def test_build_chapter_reuses_cached_summary(chapter_gen):
    """Unchanged boundaries reuse the previous AI summary without an API call."""
    chapter_gen.use_mock = False
    chapter_gen.client = MagicMock()
    cache = {(0.0, 120.0): ("Cached Title", "Cached summary", "cached segment")}

    chapter = chapter_gen._build_chapter(
        video_id=1,
        chapter_number=1,
        start_time=0.0,
        end_time=120.0,
        transcript_text="some transcript",
        visual_desc="",
        summary_cache=cache,
    )

    assert chapter.title == "Cached Title"
    assert chapter.summary == "Cached summary"
    assert chapter.transcript_segment == "cached segment"
    chapter_gen.client.generate_structured.assert_not_called()


def test_build_chapter_cache_miss_calls_api(chapter_gen):
    """A new time range is summarized fresh even when a cache is present."""
    chapter_gen.use_mock = False
    chapter_gen.client = MagicMock()
    chapter_gen.client.generate_structured.return_value = ChapterSummary(
        title="New Title", summary="New summary"
    )
    cache = {(0.0, 120.0): ("Cached Title", "Cached summary", "cached segment")}

    chapter = chapter_gen._build_chapter(
        video_id=1,
        chapter_number=2,
        start_time=120.0,
        end_time=300.0,
        transcript_text="some transcript",
        visual_desc="",
        summary_cache=cache,
    )

    assert chapter.title == "New Title"
    chapter_gen.client.generate_structured.assert_called_once()


def test_generate_chapters_from_assemblyai(chapter_gen):
    """AssemblyAI auto-chapters convert to Chapter rows without any Gemini call."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=600)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="t")

    chapter_gen.transcript_gen.get_auto_chapters = Mock(
        return_value=[
            {
                "headline": "Introduction",
                "summary": "The opening.",
                "gist": "intro",
                "start": 0,
                "end": 120_000,
            },
            {
                "headline": "Deep dive",
                "summary": "The details.",
                "gist": "details",
                "start": 120_000,
                "end": 600_000,
            },
        ]
    )

    chapters = chapter_gen.generate_chapters_from_assemblyai(video, transcript)

    assert len(chapters) == 2
    assert chapters[0].title == "Introduction"
    assert chapters[0].start_time == 0
    assert chapters[0].end_time == 120
    assert chapters[1].start_time == 120
    assert chapters[1].end_time == 600


def test_generate_chapters_from_assemblyai_empty(chapter_gen):
    """Missing auto-chapters yields an empty result with a warning, not a crash."""
    video = Video(id=1, file_path="/tmp/video.mp4", file_name="video.mp4", duration=600)
    transcript = Transcript(id=1, video_id=1, file_path="/tmp/transcript.json", text="t")
    chapter_gen.transcript_gen.get_auto_chapters = Mock(return_value=[])

    assert chapter_gen.generate_chapters_from_assemblyai(video, transcript) == []


def test_get_chapters_for_video(chapter_gen):
    """Test retrieving chapters for a video."""
    mock_chapters = [
        Chapter(
            video_id=1, chapter_number=1, start_time=0, end_time=120, title="Chapter 1", summary="Summary 1"
        ),
        Chapter(
            video_id=1, chapter_number=2, start_time=120, end_time=240, title="Chapter 2", summary="Summary 2"
        ),
    ]

    mock_session = chapter_gen.db.__enter__.return_value
    mock_session.query().filter_by().order_by().all.return_value = mock_chapters

    chapters = chapter_gen.get_chapters_for_video(video_id=1)

    assert len(chapters) == 2
    assert chapters[0].title == "Chapter 1"
    assert chapters[1].title == "Chapter 2"
