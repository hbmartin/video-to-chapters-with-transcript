"""Tests for visual analyzer and local scene detection."""

from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from src.video_to_chapters.gemini import FrameChangeDescription, GeminiError
from src.video_to_chapters.models import Database, Frame
from src.video_to_chapters.scene_detector import SceneDetector
from src.video_to_chapters.visual_analyzer import VisualAnalysisError, VisualAnalyzer


@pytest.fixture
def mock_database():
    """Create mock database."""
    db = Mock(spec=Database)
    db.__enter__ = Mock(return_value=MagicMock())
    db.__exit__ = Mock(return_value=None)
    return db


@pytest.fixture
def analyzer(mock_database):
    """Create visual analyzer with mock database (explicit mock mode)."""
    return VisualAnalyzer(mock_database, use_mock=True)


def _write_image(path, value):
    """Write a small solid-color test image."""
    import cv2

    img = np.full((64, 64, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


# ----------------------------------------------------------------------
# SceneDetector (local scoring)
# ----------------------------------------------------------------------


def test_scene_detector_identical_images(tmp_path):
    """Identical frames score near zero change."""
    path1 = _write_image(tmp_path / "a.png", 128)
    path2 = _write_image(tmp_path / "b.png", 128)

    score = SceneDetector().score_pair(path1, path2)

    assert score is not None
    assert score < 0.1


def test_scene_detector_different_images(tmp_path):
    """Completely different frames score high change."""
    path1 = _write_image(tmp_path / "black.png", 0)
    path2 = _write_image(tmp_path / "white.png", 255)

    score = SceneDetector().score_pair(path1, path2)

    assert score is not None
    assert score > 0.5


def test_scene_detector_unreadable_image(tmp_path):
    """Unreadable images return None instead of a fake score."""
    path1 = _write_image(tmp_path / "a.png", 128)

    assert SceneDetector().score_pair(path1, tmp_path / "missing.png") is None


def test_scene_detector_extreme_aspect_ratio_does_not_trip_ssim(tmp_path):
    """Very wide, short frames are resized to SSIM's minimum window size."""
    import cv2

    img = np.full((1, 128, 3), 128, dtype=np.uint8)
    path1 = tmp_path / "wide1.png"
    path2 = tmp_path / "wide2.png"
    cv2.imwrite(str(path1), img)
    cv2.imwrite(str(path2), img)

    score = SceneDetector().score_pair(path1, path2)

    assert score is not None
    assert score < 0.1


# ----------------------------------------------------------------------
# VisualAnalyzer scoring
# ----------------------------------------------------------------------


def test_score_all_frames_local(mock_database, tmp_path):
    """Local scoring fills in scores without any API client."""
    analyzer = VisualAnalyzer(mock_database, use_mock=True)
    analyzer.use_mock = False  # exercise the local scoring path (no API involved)
    analyzer.db.__enter__.return_value = MagicMock()

    path1 = _write_image(tmp_path / "f1.png", 0)
    path2 = _write_image(tmp_path / "f2.png", 255)
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path=str(path1)),
        Frame(id=2, video_id=1, timestamp=30, file_path=str(path2)),
    ]

    analyzer.score_all_frames(frames)

    assert frames[1].visual_change_score is not None
    assert frames[1].visual_change_score > 0.5


def test_score_all_frames_batches_score_commit(mock_database, tmp_path):
    """Multiple local scores are persisted with one session commit."""
    analyzer = VisualAnalyzer(mock_database, use_mock=True)
    analyzer.detector = MagicMock()
    analyzer.detector.score_pair.side_effect = [0.2, 0.7]
    db_frames = {
        2: Frame(id=2, video_id=1, timestamp=30, file_path="/tmp/f2.jpg"),
        3: Frame(id=3, video_id=1, timestamp=60, file_path="/tmp/f3.jpg"),
    }
    session = mock_database.__enter__.return_value
    session.query().filter_by().first.side_effect = [db_frames[2], db_frames[3]]
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/f1.jpg"),
        Frame(id=2, video_id=1, timestamp=30, file_path="/tmp/f2.jpg"),
        Frame(id=3, video_id=1, timestamp=60, file_path="/tmp/f3.jpg"),
    ]

    analyzer.score_all_frames(frames)

    assert frames[1].visual_change_score == 0.2
    assert frames[2].visual_change_score == 0.7
    assert db_frames[2].visual_change_score == 0.2
    assert db_frames[3].visual_change_score == 0.7
    session.commit.assert_called_once()


def test_score_all_frames_skips_unreadable(mock_database, tmp_path):
    """Unreadable frames are skipped, not given fabricated scores."""
    analyzer = VisualAnalyzer(mock_database, use_mock=True)
    analyzer.use_mock = False

    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/nonexistent/f1.png"),
        Frame(id=2, video_id=1, timestamp=30, file_path="/nonexistent/f2.png"),
    ]

    analyzer.score_all_frames(frames)

    assert frames[1].visual_change_score is None


def test_detect_scene_boundaries(analyzer):
    """Test scene boundary detection."""
    # Create test frames with scores
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg", visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg", visual_change_score=0.3),
        Frame(
            id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg", visual_change_score=0.7
        ),  # Above threshold
        Frame(id=4, video_id=1, timestamp=360, file_path="/tmp/frame4.jpg", visual_change_score=0.2),
        Frame(
            id=5, video_id=1, timestamp=480, file_path="/tmp/frame5.jpg", visual_change_score=0.8
        ),  # Above threshold
    ]

    # Detect boundaries with threshold of 0.5
    boundaries = analyzer.detect_scene_boundaries(frames, threshold=0.5)

    # Should find 2 boundaries (frames 3 and 5)
    assert len(boundaries) == 2
    assert boundaries[0].id == 3
    assert boundaries[1].id == 5


def test_detect_scene_boundaries_keeps_zero_score_at_zero_threshold(analyzer):
    """A valid 0.0 score is still a boundary when the threshold is 0.0."""
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg", visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=10, file_path="/tmp/frame2.jpg", visual_change_score=0.0),
    ]

    assert analyzer.detect_scene_boundaries(frames, threshold=0.0) == [frames[1]]


# ----------------------------------------------------------------------
# Gemini boundary descriptions
# ----------------------------------------------------------------------


@patch("src.video_to_chapters.visual_analyzer.Image")
def test_describe_frame_pair_with_api(mock_image, analyzer):
    """Frame descriptions come from the structured Gemini response."""
    analyzer.use_mock = False
    analyzer.client = MagicMock()
    analyzer.client.generate_structured.return_value = FrameChangeDescription(
        description="Scene transition detected"
    )
    image_1 = MagicMock()
    image_2 = MagicMock()
    mock_image.open.side_effect = [image_1, image_2]

    frame1 = Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg")
    frame2 = Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg")

    description = analyzer.describe_frame_pair(frame1, frame2)

    assert description == "Scene transition detected"
    analyzer.client.generate_structured.assert_called_once()
    image_1.__exit__.assert_called_once()
    image_2.__exit__.assert_called_once()


@patch("src.video_to_chapters.visual_analyzer.Image")
def test_describe_frame_pair_api_failure_raises(mock_image, analyzer):
    """API failures surface as errors instead of fabricated descriptions."""
    analyzer.use_mock = False
    analyzer.client = MagicMock()
    analyzer.client.generate_structured.side_effect = GeminiError("boom")
    mock_image.open.return_value = MagicMock()

    frame1 = Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg")
    frame2 = Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg")

    with pytest.raises(VisualAnalysisError):
        analyzer.describe_frame_pair(frame1, frame2)


@patch("src.video_to_chapters.visual_analyzer.Image")
def test_describe_boundaries_skips_failures(mock_image, analyzer):
    """A failed description is skipped; the boundary itself is unaffected."""
    analyzer.use_mock = False
    analyzer.client = MagicMock()
    analyzer.client.generate_structured.side_effect = GeminiError("boom")
    analyzer.max_workers = 1
    mock_image.open.return_value = MagicMock()
    analyzer.db.__enter__.return_value = MagicMock()

    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/f1.jpg"),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/f2.jpg", visual_change_score=0.9),
    ]

    described = analyzer.describe_boundaries(frames, threshold=0.5)

    assert described == 0
    assert frames[1].visual_change_description is None
    # Boundary detection still works off the local score
    assert analyzer.detect_scene_boundaries(frames, threshold=0.5) == [frames[1]]


@patch("src.video_to_chapters.visual_analyzer.Image")
def test_describe_boundaries_batches_description_commit(mock_image, analyzer):
    """Successful descriptions are saved in one database commit."""
    analyzer.use_mock = False
    analyzer.client = MagicMock()
    analyzer.client.generate_structured.side_effect = [
        FrameChangeDescription(description="first"),
        FrameChangeDescription(description="second"),
    ]
    analyzer.max_workers = 1
    mock_image.open.return_value = MagicMock()
    db_frames = {
        2: Frame(id=2, video_id=1, timestamp=30, file_path="/tmp/f2.jpg"),
        3: Frame(id=3, video_id=1, timestamp=60, file_path="/tmp/f3.jpg"),
    }
    session = analyzer.db.__enter__.return_value
    session.query().filter_by().first.side_effect = [db_frames[2], db_frames[3]]
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/f1.jpg"),
        Frame(id=2, video_id=1, timestamp=30, file_path="/tmp/f2.jpg", visual_change_score=0.9),
        Frame(id=3, video_id=1, timestamp=60, file_path="/tmp/f3.jpg", visual_change_score=0.8),
    ]

    described = analyzer.describe_boundaries(frames, threshold=0.5)

    assert described == 2
    assert frames[1].visual_change_description == "first"
    assert frames[2].visual_change_description == "second"
    assert db_frames[2].visual_change_description == "first"
    assert db_frames[3].visual_change_description == "second"
    session.commit.assert_called_once()


def test_describe_boundaries_only_calls_api_for_boundaries(analyzer):
    """Frames below the threshold never reach the API."""
    analyzer.use_mock = False
    analyzer.client = MagicMock()
    analyzer.client.generate_structured.return_value = FrameChangeDescription(description="d")
    analyzer.db.__enter__.return_value = MagicMock()

    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/f1.jpg"),
        Frame(id=2, video_id=1, timestamp=30, file_path="/tmp/f2.jpg", visual_change_score=0.1),
        Frame(id=3, video_id=1, timestamp=60, file_path="/tmp/f3.jpg", visual_change_score=0.2),
    ]

    with patch("src.video_to_chapters.visual_analyzer.Image"):
        described = analyzer.describe_boundaries(frames, threshold=0.5)

    assert described == 0
    analyzer.client.generate_structured.assert_not_called()


def test_analyze_all_frames_mock(analyzer):
    """Full analysis works end-to-end in mock mode."""
    analyzer.db.__enter__.return_value = MagicMock()
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg"),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg"),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg"),
    ]

    results = analyzer.analyze_all_frames(frames)

    # Should analyze 2 pairs (1-2 and 2-3)
    assert len(results) == 2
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


# ----------------------------------------------------------------------
# Summary statistics
# ----------------------------------------------------------------------


def test_get_visual_summary(analyzer):
    """Test visual summary generation."""
    # Test with analyzed frames
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg", visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg", visual_change_score=0.3),
        Frame(id=3, video_id=1, timestamp=240, file_path="/tmp/frame3.jpg", visual_change_score=0.7),
        Frame(id=4, video_id=1, timestamp=360, file_path="/tmp/frame4.jpg", visual_change_score=0.2),
    ]

    summary = analyzer.get_visual_summary(frames)

    assert summary["total_frames"] == 4
    assert summary["analyzed_frames"] == 3  # One frame has None score
    assert summary["average_change"] == pytest.approx(0.4, 0.01)  # (0.3+0.7+0.2)/3
    assert summary["max_change"] == 0.7
    assert summary["min_change"] == 0.2
    assert summary["scene_changes"] == 1  # One frame above 0.5 threshold


def test_get_visual_summary_empty(analyzer):
    """Test visual summary with no analyzed frames."""
    frames = [
        Frame(id=1, video_id=1, timestamp=0, file_path="/tmp/frame1.jpg", visual_change_score=None),
        Frame(id=2, video_id=1, timestamp=120, file_path="/tmp/frame2.jpg", visual_change_score=None),
    ]

    summary = analyzer.get_visual_summary(frames)

    assert summary["total_frames"] == 2
    assert summary["analyzed_frames"] == 0
    assert summary["average_change"] == 0
    assert summary["max_change"] == 0
    assert summary["min_change"] == 0
    assert summary["scene_changes"] == 0
