"""Tests for output formatter."""

import pytest
from src.video_to_chapters.output_formatter import OutputFormatter
from src.video_to_chapters.models import Chapter


def create_test_chapters():
    """Create test chapter data."""
    return [
        Chapter(
            video_id=1,
            chapter_number=1,
            start_time=0,
            end_time=120,
            title="Introduction",
            summary="Overview of the main topics.",
            transcript_segment="Welcome to our presentation..."
        ),
        Chapter(
            video_id=1,
            chapter_number=2,
            start_time=120,
            end_time=300,
            title="Main Content",
            summary="Deep dive into the subject matter.",
            transcript_segment="Let's explore the details..."
        ),
        Chapter(
            video_id=1,
            chapter_number=3,
            start_time=300,
            end_time=420,
            title="Conclusion",
            summary="Wrapping up and key takeaways.",
            transcript_segment="In summary..."
        )
    ]


def test_format_youtube():
    """Test YouTube format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_youtube(chapters)

    assert "📚 Chapters:" in output
    assert "00:00 - Introduction" in output
    assert "02:00 - Main Content" in output
    assert "05:00 - Conclusion" in output
    assert "Overview of the main topics" in output


def test_format_vimeo():
    """Test Vimeo format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_vimeo(chapters)

    assert "Chapters:" in output
    assert "0 Introduction" in output
    assert "120 Main Content" in output
    assert "300 Conclusion" in output


def test_format_spotify():
    """Test Spotify/Podcast format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_spotify(chapters)

    assert "Episode Chapters:" in output
    assert "[00:00] Introduction" in output
    assert "[02:00] Main Content" in output
    assert "Deep dive into the subject matter" in output


def test_format_json():
    """Test JSON format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_json(chapters)

    assert output["total_chapters"] == 3
    assert len(output["chapters"]) == 3
    assert output["chapters"][0]["title"] == "Introduction"
    assert output["chapters"][0]["start_time"] == 0
    assert output["chapters"][0]["timestamp"] == "00:00"


def test_format_markdown():
    """Test Markdown format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_markdown(chapters)

    assert "# Video Chapters" in output
    assert "## 00:00 - Introduction" in output
    assert "## 02:00 - Main Content" in output
    assert "**Transcript excerpt:**" in output


def test_format_srt():
    """Test SRT subtitle format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_srt(chapters)

    lines = output.strip().split('\n')
    assert lines[0] == "1"
    assert "00:00:00,000 --> 00:02:00,000" in lines[1]
    assert lines[2] == "Introduction"


def test_format_plain_text():
    """Test plain text format generation."""
    chapters = create_test_chapters()
    output = OutputFormatter.format_plain_text(chapters)

    assert "VIDEO CHAPTERS" in output
    assert "00:00 - Introduction" in output
    assert "Overview of the main topics" in output


def test_empty_chapters():
    """Test formatting with empty chapter list."""
    chapters = []

    assert OutputFormatter.format_youtube(chapters) == ""
    assert OutputFormatter.format_vimeo(chapters) == ""
    assert OutputFormatter.format_spotify(chapters) == ""
    assert OutputFormatter.format_json(chapters) == {"chapters": []}
    assert OutputFormatter.format_markdown(chapters) == ""
    assert OutputFormatter.format_srt(chapters) == ""
    assert OutputFormatter.format_plain_text(chapters) == ""


def test_timestamp_formatted():
    """Test timestamp formatting."""
    # Test with hours
    chapter = Chapter(
        video_id=1,
        chapter_number=1,
        start_time=3665,  # 1 hour, 1 minute, 5 seconds
        end_time=3700,
        title="Test",
        summary="Test summary"
    )
    assert chapter.timestamp_formatted == "01:01:05"

    # Test without hours
    chapter = Chapter(
        video_id=1,
        chapter_number=1,
        start_time=125,  # 2 minutes, 5 seconds
        end_time=200,
        title="Test",
        summary="Test summary"
    )
    assert chapter.timestamp_formatted == "02:05"


def test_seconds_to_srt_time():
    """Test SRT time format conversion."""
    assert OutputFormatter._seconds_to_srt_time(0) == "00:00:00,000"
    assert OutputFormatter._seconds_to_srt_time(61.5) == "00:01:01,500"
    assert OutputFormatter._seconds_to_srt_time(3661.25) == "01:01:01,250"