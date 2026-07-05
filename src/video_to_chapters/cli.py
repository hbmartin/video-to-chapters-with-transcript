"""Command-line interface for video chapter generation."""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import click
from loguru import logger
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

from .chapter_generator import ChapterGenerator
from .config import config
from .frame_extractor import FrameExtractor
from .gemini import GeminiError
from .models import Chapter, Database, Video
from .output_formatter import OutputFormatter
from .transcript_generator import TranscriptGenerator
from .video_ingestion import VideoIngestion
from .visual_analyzer import VisualAnalyzer

console = Console(stderr=True)

# Single source of truth for output formats (replaces the old if/elif ladders)
FORMATTERS: dict[str, Callable[[list[Chapter]], str]] = {
    "youtube": OutputFormatter.format_youtube,
    "vimeo": OutputFormatter.format_vimeo,
    "spotify": OutputFormatter.format_spotify,
    "markdown": OutputFormatter.format_markdown,
    "srt": OutputFormatter.format_srt,
    "plain": OutputFormatter.format_plain_text,
    "json": lambda chapters: json.dumps(OutputFormatter.format_json(chapters), indent=2),
}

FORMAT_CHOICES = [*FORMATTERS, "all"]


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    logger.remove()  # Remove default handler
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
    )


def emit_chapters(chapters: list[Chapter], output_format: str, output: str | None) -> None:
    """Render chapters in the requested format, optionally saving to a file."""
    if output_format == "all":
        OutputFormatter.print_all_formats(chapters)
        rendered = OutputFormatter.format_plain_text(chapters)
    else:
        rendered = FORMATTERS[output_format](chapters)
        click.echo(rendered)

    if output:
        Path(output).write_text(rendered)
        logger.success(f"Output saved to: {output}")


def _progress_bar() -> Progress:
    """Create a rich progress bar for a pipeline stage."""
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )


def _validate_runtime_config(require_api_keys: bool) -> None:
    """Fail command startup before invalid config reaches API clients."""
    if not config.validate(require_api_keys=require_api_keys):
        raise click.ClickException("Invalid configuration; check logs for details")


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def main(verbose: bool) -> None:
    """Generate timestamped chapters for video content."""
    setup_logging(verbose)


@main.command()
@click.argument("video_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-t",
    "--threshold",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Visual change threshold (0.0-1.0).",
)
@click.option(
    "-f", "--format", "output_format", type=click.Choice(FORMAT_CHOICES), default="all", help="Output format."
)
@click.option("-o", "--output", type=click.Path(dir_okay=False), help="Save output to file.")
@click.option(
    "--auto-chapters",
    is_flag=True,
    help="Use AssemblyAI's built-in chapter detection instead of visual analysis (baseline mode).",
)
@click.option("--dry-run", is_flag=True, help="Estimate the work and API usage without processing anything.")
@click.option("--mock", is_flag=True, help="Use fake AI responses instead of calling APIs (testing only).")
def process(
    video_path: Path,
    threshold: float | None,
    output_format: str,
    output: str | None,
    auto_chapters: bool,
    dry_run: bool,
    mock: bool,
) -> None:
    """Process a video file to generate chapters."""
    use_mock = mock or config.mock_mode

    if dry_run:
        _validate_runtime_config(require_api_keys=False)
        _dry_run_estimate(video_path, auto_chapters)
        return

    _validate_runtime_config(require_api_keys=not use_mock)
    config.ensure_directories()

    db = Database(config.database_path)
    db.create_tables()

    # Step 1: Ingest video
    logger.info(f"Processing video: {video_path}")
    ingestion = VideoIngestion(db)
    video = ingestion.ingest_video(str(video_path))
    if not video:
        raise click.ClickException("Failed to ingest video")
    video_id = video.id

    # Step 2: Generate transcript
    logger.info("Generating transcript...")
    transcript_gen = TranscriptGenerator(db, use_mock=use_mock)
    with console.status("Transcribing audio (this can take a while)..."):
        transcript = transcript_gen.generate_transcript(video_id, auto_chapters=auto_chapters)
    if not transcript:
        logger.warning("Failed to generate transcript, continuing without it")

    if auto_chapters:
        # Baseline mode: chapters come straight from AssemblyAI
        if not transcript:
            raise click.ClickException("Auto-chapters mode requires a transcript")
        chapter_gen = ChapterGenerator(db, use_mock=True)  # no Gemini needed
        with db as session:
            video = session.query(Video).filter_by(id=video_id).first()
            session.query(Chapter).filter_by(video_id=video_id).delete()
            session.commit()
        chapters = chapter_gen.generate_chapters_from_assemblyai(video, transcript)
        if not chapters:
            raise click.ClickException("No chapters generated")
        logger.success(f"Generated {len(chapters)} chapters (AssemblyAI baseline)")
        emit_chapters(chapters, output_format, output)
        return

    # Step 3: Extract frames
    logger.info("Extracting frames...")
    extractor = FrameExtractor(db)
    with _progress_bar() as progress:
        task = progress.add_task("Extracting frames", total=None)

        def frame_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total)

        frames = extractor.extract_frames(video_id, on_progress=frame_progress)
    if not frames:
        raise click.ClickException("Failed to extract frames")

    # Step 4: Analyze visual changes (local scoring + Gemini boundary descriptions)
    logger.info("Analyzing visual changes...")
    try:
        analyzer = VisualAnalyzer(db, use_mock=use_mock)
    except GeminiError as e:
        raise click.ClickException(str(e)) from e

    with _progress_bar() as progress:
        task = progress.add_task("Describing scene changes", total=None)

        def describe_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total)

        analyzer.analyze_all_frames(frames, on_progress=describe_progress)

    summary = analyzer.get_visual_summary(frames)
    logger.info(f"Visual analysis complete: {summary['analyzed_frames']} frames analyzed")
    logger.info(f"Average change score: {summary['average_change']:.2f}")
    logger.info(f"Scene changes detected: {summary['scene_changes']}")

    # Step 5: Generate chapters
    logger.info("Generating chapters...")
    try:
        chapter_gen = ChapterGenerator(db, use_mock=use_mock)
    except GeminiError as e:
        raise click.ClickException(str(e)) from e

    chapters = chapter_gen.regenerate_chapters(
        video_id, threshold if threshold is not None else config.visual_change_threshold
    )
    if not chapters:
        raise click.ClickException("No chapters generated")

    logger.success(f"Generated {len(chapters)} chapters")

    # Step 6: Output chapters
    emit_chapters(chapters, output_format, output)


def _dry_run_estimate(video_path: Path, auto_chapters: bool) -> None:
    """Print an estimate of the work and API usage for a video."""
    db = Database(":memory:")
    ingestion = VideoIngestion(db)
    metadata = ingestion.get_video_metadata(video_path)
    duration = metadata["duration"] if metadata else ingestion._get_duration_opencv(video_path)
    if not duration:
        raise click.ClickException("Could not read video duration (is ffprobe installed?)")
    minutes = duration / 60
    n_frames = int(duration // config.frame_interval_seconds) + 1
    n_pairs = max(0, n_frames - 1)

    click.echo(f"Video: {video_path} ({minutes:.1f} minutes)")
    click.echo("")
    click.echo("Estimated work:")
    click.echo(f"  AssemblyAI transcription: {minutes:.1f} minutes of audio (billed per minute)")
    if auto_chapters:
        click.echo("  AssemblyAI auto-chapters: included with transcription")
        click.echo("  Gemini calls: 0 (baseline mode)")
    else:
        click.echo(f"  Frame extraction: {n_frames} frames at {config.frame_interval_seconds}s intervals")
        click.echo(f"  Local scene scoring: {n_pairs} frame pairs (free, no API)")
        click.echo(
            f"  Gemini vision calls: one per detected scene boundary (at most {n_pairs}; typically far fewer)"
        )
        click.echo("  Gemini text calls: one per chapter (boundaries + 1)")
    click.echo("")
    click.echo("No processing was performed (--dry-run).")


@main.command(name="list")
def list_videos() -> None:
    """List all processed videos."""
    db = Database(config.database_path)
    db.create_tables()

    with db as session:
        videos = session.query(Video).all()

        if not videos:
            logger.info("No videos in database")
            return

        logger.info(f"Found {len(videos)} videos:")
        for video in videos:
            status = "✓" if video.processed_at else "○"
            duration = f"{video.duration:.1f}s" if video.duration else "unknown duration"
            logger.info(f"  {status} [{video.id}] {video.file_name} ({duration})")


@main.command()
@click.option(
    "-i", "--video-id", type=int, default=None, help="Video ID (uses most recent if not specified)."
)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(FORMAT_CHOICES),
    default="plain",
    help="Output format.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False), help="Save output to file.")
def show(video_id: int | None, output_format: str, output: str | None) -> None:
    """Show previously generated chapters without reprocessing."""
    db = Database(config.database_path)
    db.create_tables()

    with db as session:
        if video_id is not None:
            video = session.query(Video).filter_by(id=video_id).first()
        else:
            video = session.query(Video).order_by(Video.id.desc()).first()
        if not video:
            raise click.ClickException("No video found")

        chapters = session.query(Chapter).filter_by(video_id=video.id).order_by(Chapter.chapter_number).all()

    if not chapters:
        raise click.ClickException(
            f"No chapters for video {video.id} ({video.file_name}). Run 'process' first."
        )

    logger.info(f"Chapters for [{video.id}] {video.file_name}:")
    emit_chapters(chapters, output_format, output)


@main.command()
@click.option(
    "-i", "--video-id", type=int, default=None, help="Video ID (uses most recent if not specified)."
)
@click.option(
    "-t",
    "--threshold",
    type=click.FloatRange(0.0, 1.0),
    required=True,
    help="New visual change threshold (0.0-1.0).",
)
@click.option(
    "-f", "--format", "output_format", type=click.Choice(FORMAT_CHOICES), default="all", help="Output format."
)
@click.option("--mock", is_flag=True, help="Use fake AI responses instead of calling APIs (testing only).")
def regenerate(video_id: int | None, threshold: float, output_format: str, mock: bool) -> None:
    """Regenerate chapters with a different threshold (reuses cached summaries)."""
    use_mock = mock or config.mock_mode
    _validate_runtime_config(require_api_keys=not use_mock)

    db = Database(config.database_path)

    with db as session:
        if video_id is not None:
            video = session.query(Video).filter_by(id=video_id).first()
        else:
            video = session.query(Video).order_by(Video.id.desc()).first()
        if not video:
            raise click.ClickException("No video found")

    logger.info(f"Regenerating chapters for: {video.file_name}")

    try:
        chapter_gen = ChapterGenerator(db, use_mock=use_mock)
    except GeminiError as e:
        raise click.ClickException(str(e)) from e

    chapters = chapter_gen.regenerate_chapters(video.id, threshold)
    if not chapters:
        raise click.ClickException("No chapters generated")

    logger.success(f"Generated {len(chapters)} chapters with threshold {threshold}")
    emit_chapters(chapters, output_format, None)


if __name__ == "__main__":
    main()
