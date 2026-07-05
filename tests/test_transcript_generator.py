"""Tests for transcript generator business logic."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import assemblyai as aai
import pytest

from src.video_to_chapters.models import Database, Transcript
from src.video_to_chapters.transcript_generator import (
    WORDS_PER_SECOND,
    TranscriptGenerator,
    TranscriptionTimeoutError,
)


@pytest.fixture
def mock_database():
    """Create mock database."""
    db = Mock(spec=Database)
    db.__enter__ = Mock(return_value=MagicMock())
    db.__exit__ = Mock(return_value=None)
    return db


@pytest.fixture
def generator(mock_database):
    """Transcript generator in explicit mock mode (no API)."""
    return TranscriptGenerator(mock_database, use_mock=True)


def _write_transcript(tmp_path: Path, data: dict) -> Transcript:
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(data))
    return Transcript(id=1, video_id=1, file_path=str(path), text=data.get("text", ""))


def test_segments_short_text_without_word_timing(generator, tmp_path):
    """Short texts must not crash the words-per-segment math (was ZeroDivisionError)."""
    transcript = _write_transcript(tmp_path, {"text": "Just a few words here", "words": []})

    segments = generator.get_transcript_segments(transcript, interval_seconds=120)

    assert len(segments) == 1
    assert segments[0].text == "Just a few words here"
    assert segments[0].start_time == 0
    assert segments[0].end_time == pytest.approx(5 / WORDS_PER_SECOND)


def test_segments_empty_text_without_word_timing(generator, tmp_path):
    """Empty transcripts return no segments instead of crashing."""
    transcript = _write_transcript(tmp_path, {"text": "", "words": []})

    assert generator.get_transcript_segments(transcript) == []


def test_segments_long_text_without_word_timing(generator, tmp_path):
    """Long texts are chunked with monotonically increasing estimated times."""
    n_words = 1000
    text = " ".join(f"word{i}" for i in range(n_words))
    transcript = _write_transcript(tmp_path, {"text": text, "words": []})

    segments = generator.get_transcript_segments(transcript, interval_seconds=60)

    words_per_segment = int(60 * WORDS_PER_SECOND)
    assert len(segments) == -(-n_words // words_per_segment)  # ceil division
    for prev, curr in zip(segments, segments[1:], strict=False):
        assert curr.start_time == prev.end_time
        assert curr.end_time > curr.start_time
    # All words preserved
    total_words = sum(len(s.text.split()) for s in segments)
    assert total_words == n_words


def test_segments_with_word_timing(generator, tmp_path):
    """Word-level timing groups words into interval-sized segments."""
    words = [
        {"text": f"w{i}", "start": i * 1000, "end": i * 1000 + 500}
        for i in range(0, 300, 10)  # words at 0s, 10s, ... 290s
    ]
    transcript = _write_transcript(tmp_path, {"text": "irrelevant", "words": words})

    segments = generator.get_transcript_segments(transcript, interval_seconds=120)

    assert len(segments) == 3  # 0-120, 120-240, 240-290
    assert segments[0].start_time == 0
    assert segments[1].start_time == 120
    assert segments[2].start_time == 240


def test_segments_with_initial_silence_start_at_first_word(generator, tmp_path):
    """Initial silence must not force the first segment to start at zero."""
    words = [
        {"text": "first", "start": 45_000, "end": 46_000},
        {"text": "second", "start": 70_000, "end": 71_000},
        {"text": "third", "start": 80_000, "end": 81_000},
    ]
    transcript = _write_transcript(tmp_path, {"text": "first second third", "words": words})

    segments = generator.get_transcript_segments(transcript, interval_seconds=30)

    assert len(segments) == 2
    assert segments[0].start_time == 45
    assert segments[0].text == "first second"
    assert segments[1].start_time == 80


def test_get_transcript_at_time(generator, tmp_path):
    """Words are filtered to the requested time range."""
    words = [
        {"text": "early", "start": 1_000, "end": 2_000},
        {"text": "middle", "start": 60_000, "end": 61_000},
        {"text": "late", "start": 200_000, "end": 201_000},
    ]
    transcript = _write_transcript(tmp_path, {"text": "early middle late", "words": words})

    assert generator.get_transcript_at_time(transcript, 50, 100) == "middle"
    assert generator.get_transcript_at_time(transcript, 0, 300) == "early middle late"


def test_get_transcript_at_time_uses_utterance_timing_without_words(generator, tmp_path):
    """Without word timing, utterance timing is still used for chapter windows."""
    data = {
        "text": "opening target closing",
        "words": [],
        "utterances": [
            {"text": "opening", "start": 0, "end": 10_000},
            {"text": "target", "start": 60_000, "end": 65_000},
            {"text": "closing", "start": 200_000, "end": 205_000},
        ],
    }
    transcript = _write_transcript(tmp_path, data)

    assert generator.get_transcript_at_time(transcript, 50, 100) == "target"


def test_extract_audio_uses_unique_temp_files(generator, monkeypatch):
    """Concurrent runs must not clobber each other's audio file."""
    captured_paths = []

    def fake_run(cmd, **kwargs):
        captured_paths.append(Path(cmd[-1]))
        return MagicMock(returncode=0)

    monkeypatch.setattr("src.video_to_chapters.transcript_generator.subprocess.run", fake_run)

    video = Path("/tmp/myvideo.mp4")
    path1 = generator.extract_audio(video)
    path2 = generator.extract_audio(video)

    try:
        assert path1 != path2
        assert path1.suffix == ".wav"
        assert "myvideo" in path1.name
    finally:
        for p in (path1, path2):
            if p:
                p.unlink(missing_ok=True)


def test_transcribe_with_timeout_raises_when_deadline_expires(generator, monkeypatch, tmp_path):
    """Polling stops at the app-level timeout without leaving a worker thread alive."""
    fake_transcript = SimpleNamespace(
        id="transcript-id",
        status=aai.TranscriptStatus.queued,
    )
    monkeypatch.setattr(
        "src.video_to_chapters.transcript_generator.config.assemblyai_transcription_timeout_seconds", 0.01
    )
    monkeypatch.setattr(
        "src.video_to_chapters.transcript_generator.time.monotonic",
        MagicMock(side_effect=[0.0, 0.0, 0.02]),
    )
    fake_sleep = MagicMock()
    monkeypatch.setattr("src.video_to_chapters.transcript_generator.time.sleep", fake_sleep)
    generator.transcriber = MagicMock()
    generator.transcriber.submit.return_value = fake_transcript

    with pytest.raises(TranscriptionTimeoutError):
        generator._transcribe_with_timeout(tmp_path / "audio.wav", MagicMock())

    generator.transcriber.submit.assert_called_once()
    fake_sleep.assert_called_once_with(0.01)


def test_transcribe_with_timeout_polls_until_completed(generator, monkeypatch, tmp_path):
    """Submitted transcripts are refreshed until they reach a terminal status."""
    queued = SimpleNamespace(
        id="transcript-id",
        status=aai.TranscriptStatus.queued,
    )
    completed = SimpleNamespace(status=aai.TranscriptStatus.completed)
    monkeypatch.setattr(
        "src.video_to_chapters.transcript_generator.config.assemblyai_transcription_timeout_seconds", 5
    )
    monkeypatch.setattr(
        "src.video_to_chapters.transcript_generator.time.monotonic",
        MagicMock(side_effect=[0.0, 0.0, 0.0]),
    )
    fake_sleep = MagicMock()
    monkeypatch.setattr("src.video_to_chapters.transcript_generator.time.sleep", fake_sleep)
    generator.transcriber = MagicMock()
    generator.transcriber.submit.return_value = queued
    generator._refresh_transcript = MagicMock(return_value=completed)

    result = generator._transcribe_with_timeout(tmp_path / "audio.wav", MagicMock())

    assert result is completed
    fake_sleep.assert_called_once_with(3.0)
    generator._refresh_transcript.assert_called_once_with(queued, timeout_seconds=5.0)


def test_transcribe_with_timeout_bounds_refresh_by_remaining_deadline(generator, monkeypatch):
    """The final status refresh uses the time left after sleeping."""
    queued = SimpleNamespace(id="transcript-id", status=aai.TranscriptStatus.queued)
    completed = SimpleNamespace(status=aai.TranscriptStatus.completed)
    generator.assemblyai_polling_interval_seconds = 3.0
    monkeypatch.setattr(
        "src.video_to_chapters.transcript_generator.time.monotonic",
        MagicMock(side_effect=[0.0, 4.5]),
    )
    fake_sleep = MagicMock()
    monkeypatch.setattr("src.video_to_chapters.transcript_generator.time.sleep", fake_sleep)
    generator._refresh_transcript = MagicMock(return_value=completed)

    result = generator._wait_for_transcript(queued, deadline=5.0, timeout_seconds=5.0)

    assert result is completed
    fake_sleep.assert_called_once_with(3.0)
    generator._refresh_transcript.assert_called_once_with(queued, timeout_seconds=0.5)


def test_refresh_transcript_uses_public_client_with_per_request_timeout(generator):
    """Refreshing does not require private Transcript internals and bounds the HTTP request."""
    response = SimpleNamespace(
        status_code=200,
        json=MagicMock(
            return_value={
                "id": "transcript-id",
                "status": "completed",
                "text": "done",
                "words": [{"text": "done", "start": 0, "end": 100, "confidence": 0.99}],
            }
        ),
    )
    http_client = SimpleNamespace(get=MagicMock(return_value=response))
    generator.assemblyai_client = SimpleNamespace(http_client=http_client)
    transcript = SimpleNamespace(id="transcript-id", status=aai.TranscriptStatus.processing)

    refreshed = generator._refresh_transcript(transcript, timeout_seconds=0.25)

    http_client.get.assert_called_once_with("/v2/transcript/transcript-id", timeout=0.25)
    assert refreshed.id == "transcript-id"
    assert refreshed.status == "completed"
    assert refreshed.words[0].text == "done"
    assert refreshed.utterances is None
    assert refreshed.chapters is None


def test_get_speaker_transcript_at_time(generator, tmp_path):
    """Diarized utterances are formatted with speaker labels for a time range."""
    utterances = [
        {"text": "Hello there.", "start": 0, "end": 5_000, "speaker": "A"},
        {"text": "Hi, thanks for having me.", "start": 5_000, "end": 10_000, "speaker": "B"},
        {"text": "Later remark.", "start": 500_000, "end": 505_000, "speaker": "A"},
    ]
    transcript = _write_transcript(tmp_path, {"text": "full text", "words": [], "utterances": utterances})

    labeled = generator.get_speaker_transcript_at_time(transcript, 0, 60)

    assert "Speaker A: Hello there." in labeled
    assert "Speaker B: Hi, thanks for having me." in labeled
    assert "Later remark" not in labeled


def test_get_speaker_transcript_empty_without_utterances(generator, tmp_path):
    """No utterances -> empty string so callers can fall back to plain text."""
    transcript = _write_transcript(tmp_path, {"text": "full text", "words": []})

    assert generator.get_speaker_transcript_at_time(transcript, 0, 60) == ""


def test_get_auto_chapters(generator, tmp_path):
    """AssemblyAI auto-chapters are read back from the transcript JSON."""
    auto = [{"headline": "Intro", "summary": "The intro.", "gist": "intro", "start": 0, "end": 60_000}]
    transcript = _write_transcript(tmp_path, {"text": "t", "words": [], "auto_chapters": auto})

    assert generator.get_auto_chapters(transcript) == auto


def test_mock_transcript_requires_explicit_opt_in(mock_database):
    """Without mock mode and without an API key, generation fails loudly."""
    generator = TranscriptGenerator(mock_database, use_mock=False)
    generator.transcriber = None

    # Existing-transcript check returns None
    session = mock_database.__enter__.return_value
    session.query().filter_by().first.return_value = None

    # A video exists
    video = MagicMock()
    video.id = 1

    result = generator.generate_transcript(1)
    assert result is None
