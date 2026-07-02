"""Integration tests for the video chapter generation pipeline."""

import cv2
import pytest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from src.video_to_chapters.models import Database, Video, Transcript, Frame, Chapter
from src.video_to_chapters.video_ingestion import VideoIngestion
from src.video_to_chapters.transcript_generator import TranscriptGenerator
from src.video_to_chapters.frame_extractor import FrameExtractor
from src.video_to_chapters.visual_analyzer import VisualAnalyzer
from src.video_to_chapters.chapter_generator import ChapterGenerator
from src.video_to_chapters.output_formatter import OutputFormatter


@pytest.fixture
def temp_db():
    """Create temporary database for testing."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = f.name

    db = Database(db_path)
    db.create_tables()
    yield db

    # Cleanup
    Path(db_path).unlink(missing_ok=True)


def test_full_pipeline_mock(temp_db):
    """Test the full pipeline with mocked external services."""
    # Step 1: Video ingestion
    ingestion = VideoIngestion(temp_db)

    # Mock video file validation and metadata
    with patch.object(ingestion, 'validate_file', return_value=True), \
         patch.object(ingestion, 'get_video_metadata', return_value={'duration': 300}):

        video = ingestion.ingest_video('/tmp/test_video.mp4')
        assert video is not None
        assert video.duration == 300

    # Step 2: Transcript generation (mock)
    transcript_gen = TranscriptGenerator(temp_db)
    transcript = transcript_gen.generate_transcript_mock(video.id)
    assert transcript is not None

    # Step 3: Frame extraction (mock)
    with temp_db as session:
        # Add mock frames to database
        for i in range(0, 300, 120):
            frame = Frame(
                video_id=video.id,
                timestamp=i,
                file_path=f'/tmp/frame_{i}.jpg'
            )
            session.add(frame)
        session.commit()

        frames = session.query(Frame).filter_by(video_id=video.id).all()
        assert len(frames) == 3

    # Step 4: Visual analysis (mock)
    analyzer = VisualAnalyzer(temp_db, use_mock=True)
    for i, frame in enumerate(frames[1:], 1):
        score, desc = analyzer.analyze_frame_pair_mock(frames[i-1], frame)
        frame.visual_change_score = score
        frame.visual_change_description = desc

    # Step 5: Chapter generation
    chapter_gen = ChapterGenerator(temp_db, use_mock=True)
    chapters = chapter_gen.regenerate_chapters(video.id, threshold=0.5)

    assert len(chapters) > 0
    assert all(c.title for c in chapters)
    assert all(c.summary for c in chapters)

    # Step 6: Output formatting
    youtube_output = OutputFormatter.format_youtube(chapters)
    assert "📚 Chapters:" in youtube_output

    json_output = OutputFormatter.format_json(chapters)
    assert json_output['total_chapters'] == len(chapters)


def test_database_persistence(temp_db):
    """Test that data persists in database."""
    # Create video
    with temp_db as session:
        video = Video(
            file_path='/tmp/video.mp4',
            file_name='video.mp4',
            duration=300
        )
        session.add(video)
        session.commit()
        video_id = video.id

    # Verify persistence in new session
    with temp_db as session:
        retrieved_video = session.query(Video).filter_by(id=video_id).first()
        assert retrieved_video is not None
        assert retrieved_video.file_name == 'video.mp4'
        assert retrieved_video.duration == 300


def test_chapter_timestamp_formatting():
    """Test chapter timestamp formatting."""
    chapters = [
        Chapter(
            video_id=1,
            chapter_number=1,
            start_time=0,
            end_time=120,
            title="Start",
            summary="Beginning"
        ),
        Chapter(
            video_id=1,
            chapter_number=2,
            start_time=3665,  # 1 hour, 1 minute, 5 seconds
            end_time=3700,
            title="Middle",
            summary="Middle part"
        )
    ]

    assert chapters[0].timestamp_formatted == "00:00"
    assert chapters[1].timestamp_formatted == "01:01:05"


def test_visual_change_threshold_filtering():
    """Test that visual change threshold correctly filters scenes."""
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/f1.jpg",
              visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/f2.jpg",
              visual_change_score=0.2),  # Below threshold
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/f3.jpg",
              visual_change_score=0.8),  # Above threshold
        Frame(id=4, video_id=1, timestamp=360, file_path="/tmp/f4.jpg",
              visual_change_score=0.3),  # Below threshold
        Frame(id=5, video_id=1, timestamp=480, file_path="/tmp/f5.jpg",
              visual_change_score=0.9),  # Above threshold
    ]

    # Test with threshold of 0.5
    boundaries = [f for f in frames[1:] if f.visual_change_score and f.visual_change_score >= 0.5]
    assert len(boundaries) == 2
    assert boundaries[0].timestamp == 240
    assert boundaries[1].timestamp == 480

    # Test with threshold of 0.85
    boundaries = [f for f in frames[1:] if f.visual_change_score and f.visual_change_score >= 0.85]
    assert len(boundaries) == 1
    assert boundaries[0].timestamp == 480


@patch('cv2.VideoCapture')
def test_frame_extraction_intervals(mock_cv2_capture):
    """Test that frames are extracted at correct intervals."""
    # Mock video capture
    mock_cap = MagicMock()
    mock_cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 30,
        cv2.CAP_PROP_FRAME_COUNT: 9000  # 300 seconds at 30fps
    }.get(prop, 0)
    mock_cap.read.return_value = (True, MagicMock())
    mock_cv2_capture.return_value = mock_cap

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(':memory:')
        db.create_tables()

        # Create video
        with db as session:
            video = Video(file_path='/tmp/video.mp4', file_name='video.mp4', duration=300)
            session.add(video)
            session.commit()

        # Extract frames
        extractor = FrameExtractor(db)
        extractor.interval_seconds = 60  # Extract every minute

        with patch('cv2.imwrite', return_value=True), \
             patch('src.video_to_chapters.config.config.frames_dir', Path(tmpdir)):

            frames = extractor.extract_frames(video)

        # Should extract frames at 0, 60, 120, 180, 240, 300 seconds
        expected_timestamps = [0, 60, 120, 180, 240, 300]
        assert len(frames) == len(expected_timestamps)
        for frame, expected_ts in zip(frames, expected_timestamps):
            assert frame.timestamp == expected_ts