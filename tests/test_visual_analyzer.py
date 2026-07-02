"""Tests for visual analyzer."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from src.video_to_chapters.visual_analyzer import VisualAnalyzer
from src.video_to_chapters.models import Frame, Database


@pytest.fixture
def mock_database():
    """Create mock database."""
    db = Mock(spec=Database)
    db.__enter__ = Mock(return_value=Mock())
    db.__exit__ = Mock(return_value=None)
    return db


@pytest.fixture
def analyzer(mock_database):
    """Create visual analyzer with mock database."""
    return VisualAnalyzer(mock_database)


def test_analyze_frame_pair_mock(analyzer):
    """Test mock frame analysis when no API is available."""
    # Create test frames
    frame1 = Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg")
    frame2 = Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg")

    # Analyze with mock (no API key)
    analyzer.model = None
    score, description = analyzer.analyze_frame_pair_mock(frame1, frame2)

    # Check results are in valid range
    assert 0 <= score <= 1
    assert isinstance(description, str)
    assert len(description) > 0


def test_detect_scene_boundaries(analyzer):
    """Test scene boundary detection."""
    # Create test frames with scores
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg",
              visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg",
              visual_change_score=0.3),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg",
              visual_change_score=0.7),  # Above threshold
        Frame(id=4, video_id=1, timestamp=360, file_path="/tmp/frame4.jpg",
              visual_change_score=0.2),
        Frame(id=5, video_id=1, timestamp=480, file_path="/tmp/frame5.jpg",
              visual_change_score=0.8),  # Above threshold
    ]

    # Detect boundaries with threshold of 0.5
    boundaries = analyzer.detect_scene_boundaries(frames, threshold=0.5)

    # Should find 2 boundaries (frames 3 and 5)
    assert len(boundaries) == 2
    assert boundaries[0].id == 3
    assert boundaries[1].id == 5


def test_get_visual_summary(analyzer):
    """Test visual summary generation."""
    # Test with analyzed frames
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg",
              visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg",
              visual_change_score=0.3),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg",
              visual_change_score=0.7),
        Frame(id=4, video_id=1, timestamp=360, file_path="/tmp/frame4.jpg",
              visual_change_score=0.2),
    ]

    summary = analyzer.get_visual_summary(frames)

    assert summary['total_frames'] == 4
    assert summary['analyzed_frames'] == 3  # One frame has None score
    assert summary['average_change'] == pytest.approx(0.4, 0.01)  # (0.3+0.7+0.2)/3
    assert summary['max_change'] == 0.7
    assert summary['min_change'] == 0.2
    assert summary['scene_changes'] == 1  # One frame above 0.5 threshold


def test_get_visual_summary_empty(analyzer):
    """Test visual summary with no analyzed frames."""
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg",
              visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg",
              visual_change_score=None),
    ]

    summary = analyzer.get_visual_summary(frames)

    assert summary['total_frames'] == 2
    assert summary['analyzed_frames'] == 0
    assert summary['average_change'] == 0
    assert summary['max_change'] == 0
    assert summary['min_change'] == 0
    assert summary['scene_changes'] == 0


def test_analyze_all_frames(analyzer):
    """Test analyzing all frame pairs."""
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg"),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg"),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg"),
    ]

    # Mock the analyze_frame_pair method
    analyzer.model = None  # Use mock analysis
    results = analyzer.analyze_all_frames(frames)

    # Should analyze 2 pairs (1-2 and 2-3)
    assert len(results) == 2

    # Each result should have frame, score, and description
    for frame, score, description in results:
        assert isinstance(frame, Frame)
        assert 0 <= score <= 1
        assert isinstance(description, str)


def test_analyze_all_frames_single(analyzer):
    """Test analyzing with single frame."""
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg"),
    ]

    results = analyzer.analyze_all_frames(frames)

    # Should return empty list for single frame
    assert len(results) == 0


@patch('src.video_to_chapters.visual_analyzer.Image')
@patch('src.video_to_chapters.visual_analyzer.genai')
def test_analyze_frame_pair_with_api(mock_genai, mock_image, analyzer):
    """Test frame analysis with mocked Gemini API."""
    # Setup mocks
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "CHANGE_SCORE: 0.6\nDESCRIPTION: Scene transition detected"
    mock_model.generate_content.return_value = mock_response
    analyzer.model = mock_model

    # Mock image loading
    mock_image.open.return_value = MagicMock()

    # Create test frames
    frame1 = Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg")
    frame2 = Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg")

    # Mock database session
    mock_session = MagicMock()
    mock_frame = MagicMock()
    mock_session.query().filter_by().first.return_value = mock_frame
    analyzer.db.__enter__.return_value = mock_session

    # Analyze frames
    score, description = analyzer.analyze_frame_pair(frame1, frame2)

    # Verify results
    assert score == 0.6
    assert description == "Scene transition detected"

    # Verify API was called
    mock_model.generate_content.assert_called_once()

    # Verify database update
    assert mock_frame.visual_change_score == 0.6
    assert mock_frame.visual_change_description == "Scene transition detected"