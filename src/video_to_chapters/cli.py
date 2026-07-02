"""Command-line interface for video chapter generation."""

import argparse
import sys
from pathlib import Path
from loguru import logger
from .config import config
from .models import Database, Video
from .video_ingestion import VideoIngestion
from .transcript_generator import TranscriptGenerator
from .frame_extractor import FrameExtractor
from .visual_analyzer import VisualAnalyzer
from .chapter_generator import ChapterGenerator
from .gemini import GeminiError
from .output_formatter import OutputFormatter


def setup_logging(verbose: bool = False):
    """Configure logging."""
    logger.remove()  # Remove default handler
    level = "DEBUG" if verbose else "INFO"
    logger.add(sys.stderr, level=level, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>")


def process_video(args):
    """Process a video file to generate chapters."""
    video_path = Path(args.video_path)

    # Initialize database
    db = Database(config.database_path)
    db.create_tables()

    # Step 1: Ingest video
    logger.info(f"Processing video: {video_path}")
    ingestion = VideoIngestion(db)
    video = ingestion.ingest_video(str(video_path))
    if not video:
        logger.error("Failed to ingest video")
        return 1

    # Get video ID within a session context
    with db as session:
        video = session.query(Video).filter_by(file_path=str(video_path.resolve())).first()
        if not video:
            logger.error("Could not find video in database")
            return 1
        video_id = video.id

    use_mock = args.mock or config.mock_mode

    # Step 2: Generate transcript
    logger.info("Generating transcript...")
    transcript_gen = TranscriptGenerator(db, use_mock=use_mock)
    transcript = transcript_gen.generate_transcript(video_id)
    if not transcript:
        logger.warning("Failed to generate transcript, continuing without it")

    # Step 3: Extract frames
    logger.info("Extracting frames...")
    extractor = FrameExtractor(db)
    frames = extractor.extract_frames(video_id)
    if not frames:
        logger.error("Failed to extract frames")
        return 1

    # Step 4: Analyze visual changes
    logger.info("Analyzing visual changes...")
    try:
        analyzer = VisualAnalyzer(db, use_mock=use_mock)
    except GeminiError as e:
        logger.error(str(e))
        return 1
    results = analyzer.analyze_all_frames(frames)

    # Print visual analysis summary
    summary = analyzer.get_visual_summary(frames)
    logger.info(f"Visual analysis complete: {summary['analyzed_frames']} frames analyzed")
    logger.info(f"Average change score: {summary['average_change']:.2f}")
    logger.info(f"Scene changes detected: {summary['scene_changes']}")

    # Step 5: Generate chapters
    logger.info("Generating chapters...")
    try:
        chapter_gen = ChapterGenerator(db, use_mock=use_mock)
    except GeminiError as e:
        logger.error(str(e))
        return 1

    # Use custom threshold if provided
    threshold = args.threshold if args.threshold else config.visual_change_threshold
    chapters = chapter_gen.regenerate_chapters(video_id, threshold)

    if not chapters:
        logger.warning("No chapters generated")
        return 1

    logger.success(f"Generated {len(chapters)} chapters")

    # Step 6: Output chapters
    if args.format == 'all':
        OutputFormatter.print_all_formats(chapters)
    elif args.format == 'youtube':
        print(OutputFormatter.format_youtube(chapters))
    elif args.format == 'vimeo':
        print(OutputFormatter.format_vimeo(chapters))
    elif args.format == 'spotify':
        print(OutputFormatter.format_spotify(chapters))
    elif args.format == 'markdown':
        print(OutputFormatter.format_markdown(chapters))
    elif args.format == 'srt':
        print(OutputFormatter.format_srt(chapters))
    elif args.format == 'json':
        import json
        print(json.dumps(OutputFormatter.format_json(chapters), indent=2))
    else:
        print(OutputFormatter.format_plain_text(chapters))

    # Save output if requested
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            if args.format == 'json':
                import json
                json.dump(OutputFormatter.format_json(chapters), f, indent=2)
            elif args.format == 'youtube':
                f.write(OutputFormatter.format_youtube(chapters))
            elif args.format == 'vimeo':
                f.write(OutputFormatter.format_vimeo(chapters))
            elif args.format == 'spotify':
                f.write(OutputFormatter.format_spotify(chapters))
            elif args.format == 'markdown':
                f.write(OutputFormatter.format_markdown(chapters))
            elif args.format == 'srt':
                f.write(OutputFormatter.format_srt(chapters))
            else:
                f.write(OutputFormatter.format_plain_text(chapters))
        logger.success(f"Output saved to: {output_path}")

    return 0


def list_videos(args):
    """List all processed videos."""
    db = Database(config.database_path)
    db.create_tables()

    with db as session:
        from .models import Video
        videos = session.query(Video).all()

        if not videos:
            logger.info("No videos in database")
            return 0

        logger.info(f"Found {len(videos)} videos:")
        for video in videos:
            status = "✓" if video.processed_at else "○"
            logger.info(f"  {status} [{video.id}] {video.file_name} ({video.duration:.1f}s)")

    return 0


def regenerate_chapters(args):
    """Regenerate chapters with different threshold."""
    db = Database(config.database_path)

    # Find video
    with db as session:
        from .models import Video
        if args.video_id:
            video = session.query(Video).filter_by(id=args.video_id).first()
        else:
            # Use most recent video
            video = session.query(Video).order_by(Video.id.desc()).first()

        if not video:
            logger.error("No video found")
            return 1

    logger.info(f"Regenerating chapters for: {video.file_name}")

    # Regenerate with new threshold
    try:
        chapter_gen = ChapterGenerator(db, use_mock=args.mock or config.mock_mode)
    except GeminiError as e:
        logger.error(str(e))
        return 1
    chapters = chapter_gen.regenerate_chapters(video.id, args.threshold)

    if not chapters:
        logger.warning("No chapters generated")
        return 1

    logger.success(f"Generated {len(chapters)} chapters with threshold {args.threshold}")

    # Output chapters
    OutputFormatter.print_all_formats(chapters)

    return 0


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate timestamped chapters for video content",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Process command
    process_parser = subparsers.add_parser('process', help='Process a video file')
    process_parser.add_argument('video_path', help='Path to video file')
    process_parser.add_argument(
        '-t', '--threshold',
        type=float,
        default=None,
        help='Visual change threshold (0.0-1.0)'
    )
    process_parser.add_argument(
        '-f', '--format',
        choices=['youtube', 'vimeo', 'spotify', 'markdown', 'srt', 'json', 'plain', 'all'],
        default='all',
        help='Output format'
    )
    process_parser.add_argument(
        '-o', '--output',
        help='Save output to file'
    )
    process_parser.add_argument(
        '--mock',
        action='store_true',
        help='Use fake AI responses instead of calling APIs (testing only)'
    )

    # List command
    list_parser = subparsers.add_parser('list', help='List processed videos')

    # Regenerate command
    regen_parser = subparsers.add_parser('regenerate', help='Regenerate chapters with different threshold')
    regen_parser.add_argument(
        '-i', '--video-id',
        type=int,
        help='Video ID (uses most recent if not specified)'
    )
    regen_parser.add_argument(
        '-t', '--threshold',
        type=float,
        required=True,
        help='New visual change threshold (0.0-1.0)'
    )
    regen_parser.add_argument(
        '--mock',
        action='store_true',
        help='Use fake AI responses instead of calling APIs (testing only)'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)


    # Execute command
    if args.command == 'process':
        return process_video(args)
    elif args.command == 'list':
        return list_videos(args)
    elif args.command == 'regenerate':
        return regenerate_chapters(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())