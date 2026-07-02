"""Tests for the CLI."""

from click.testing import CliRunner

from src.video_to_chapters.cli import FORMAT_CHOICES, FORMATTERS, emit_chapters, main
from src.video_to_chapters.models import Chapter


def _sample_chapters():
    return [
        Chapter(
            video_id=1, chapter_number=1, start_time=0, end_time=120, title="Intro", summary="The opening."
        ),
        Chapter(
            video_id=1,
            chapter_number=2,
            start_time=120,
            end_time=300,
            title="Main part",
            summary="The details.",
        ),
    ]


def test_formatters_cover_all_choices():
    """Every advertised format except 'all' has a formatter."""
    assert set(FORMAT_CHOICES) == set(FORMATTERS) | {"all"}


def test_all_formatters_render_chapters():
    """Each formatter produces non-empty output containing the titles."""
    chapters = _sample_chapters()
    for name, formatter in FORMATTERS.items():
        rendered = formatter(chapters)
        assert rendered, f"formatter {name} produced empty output"
        assert "Intro" in rendered, f"formatter {name} lost the chapter title"


def test_emit_chapters_writes_output_file(tmp_path):
    """emit_chapters saves the rendered format to the requested file."""
    out = tmp_path / "chapters.txt"

    emit_chapters(_sample_chapters(), "youtube", str(out))

    content = out.read_text()
    assert "Intro" in content
    assert "Main part" in content


def test_cli_help():
    """The command group exposes the expected subcommands."""
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])

    assert result.exit_code == 0
    for command in ("process", "list", "show", "regenerate"):
        assert command in result.output


def test_show_without_database(tmp_path, monkeypatch):
    """show fails cleanly when nothing has been processed."""
    monkeypatch.setattr("src.video_to_chapters.cli.config.database_path", str(tmp_path / "empty.db"))
    runner = CliRunner()

    result = runner.invoke(main, ["show"])

    assert result.exit_code != 0
    assert "No video found" in result.output


def test_process_requires_existing_file():
    """process validates the video path before doing anything."""
    runner = CliRunner()

    result = runner.invoke(main, ["process", "/nonexistent/video.mp4"])

    assert result.exit_code != 0
