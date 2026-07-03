"""Output formatting for various platforms."""

from loguru import logger

from .models import Chapter


class OutputFormatter:
    """Format chapters for different platforms."""

    @staticmethod
    def format_youtube(chapters: list[Chapter]) -> str:
        """Format chapters for YouTube description."""
        if not chapters:
            return ""

        lines = ["📚 Chapters:"]
        lines.append("")

        for chapter in chapters:
            timestamp = chapter.timestamp_formatted
            title = chapter.title
            lines.append(f"{timestamp} - {title}")

        lines.append("")
        lines.append("=" * 50)

        # Add summaries
        lines.append("")
        for chapter in chapters:
            lines.append(f"**{chapter.title}** ({chapter.timestamp_formatted})")
            lines.append(chapter.summary)
            lines.append("")

        output = "\n".join(lines)
        logger.info("Generated YouTube format chapters")
        return output

    @staticmethod
    def format_vimeo(chapters: list[Chapter]) -> str:
        """Format chapters for Vimeo description."""
        if not chapters:
            return ""

        lines = ["Chapters:"]
        lines.append("")

        for chapter in chapters:
            # Vimeo uses seconds for chapters
            seconds = int(chapter.start_time)
            title = chapter.title
            lines.append(f"{seconds} {title}")

        lines.append("")
        lines.append("-" * 50)
        lines.append("")

        # Add descriptions
        for chapter in chapters:
            lines.append(f"{chapter.title}")
            lines.append(chapter.summary)
            lines.append("")

        output = "\n".join(lines)
        logger.info("Generated Vimeo format chapters")
        return output

    @staticmethod
    def format_spotify(chapters: list[Chapter]) -> str:
        """Format chapters for Spotify/Podcast platforms."""
        if not chapters:
            return ""

        lines = ["Episode Chapters:"]
        lines.append("")

        for chapter in chapters:
            timestamp = chapter.timestamp_formatted
            title = chapter.title
            summary = chapter.summary

            lines.append(f"[{timestamp}] {title}")
            lines.append(f"  {summary}")
            lines.append("")

        output = "\n".join(lines)
        logger.info("Generated Spotify/Podcast format chapters")
        return output

    @staticmethod
    def format_json(chapters: list[Chapter]) -> dict:
        """Format chapters as JSON for programmatic use."""
        if not chapters:
            return {"chapters": []}

        chapters_data = []
        for chapter in chapters:
            chapters_data.append(
                {
                    "number": chapter.chapter_number,
                    "title": chapter.title,
                    "start_time": chapter.start_time,
                    "end_time": chapter.end_time,
                    "timestamp": chapter.timestamp_formatted,
                    "summary": chapter.summary,
                    "transcript_segment": chapter.transcript_segment,
                }
            )

        output = {"total_chapters": len(chapters), "chapters": chapters_data}

        logger.info("Generated JSON format chapters")
        return output

    @staticmethod
    def format_markdown(chapters: list[Chapter]) -> str:
        """Format chapters as Markdown."""
        if not chapters:
            return ""

        lines = ["# Video Chapters\n"]

        for chapter in chapters:
            lines.append(f"## {chapter.timestamp_formatted} - {chapter.title}\n")
            lines.append(chapter.summary)
            lines.append("")
            if chapter.transcript_segment:
                lines.append("**Transcript excerpt:**")
                lines.append(f"> {chapter.transcript_segment[:200]}...")
                lines.append("")
            lines.append("---\n")

        output = "\n".join(lines)
        logger.info("Generated Markdown format chapters")
        return output

    @staticmethod
    def format_srt(chapters: list[Chapter]) -> str:
        """Format chapters as SRT subtitle file."""
        if not chapters:
            return ""

        lines = []

        for i, chapter in enumerate(chapters, 1):
            # SRT format time: HH:MM:SS,mmm
            start_time = OutputFormatter._seconds_to_srt_time(chapter.start_time)
            end_time = OutputFormatter._seconds_to_srt_time(
                chapter.end_time if chapter.end_time else chapter.start_time + 5
            )

            lines.append(str(i))
            lines.append(f"{start_time} --> {end_time}")
            lines.append(chapter.title)
            lines.append("")  # Empty line between entries

        output = "\n".join(lines)
        logger.info("Generated SRT format chapters")
        return output

    @staticmethod
    def _seconds_to_srt_time(seconds: float) -> str:
        """Convert seconds to SRT time format (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    @staticmethod
    def format_plain_text(chapters: list[Chapter]) -> str:
        """Format chapters as plain text."""
        if not chapters:
            return ""

        lines = ["VIDEO CHAPTERS"]
        lines.append("=" * 50)
        lines.append("")

        for chapter in chapters:
            lines.append(f"{chapter.timestamp_formatted} - {chapter.title}")
            lines.append(chapter.summary)
            lines.append("")

        output = "\n".join(lines)
        logger.info("Generated plain text format chapters")
        return output

    @staticmethod
    def print_all_formats(chapters: list[Chapter]) -> None:
        """Print chapters in all available formats."""
        if not chapters:
            logger.warning("No chapters to format")
            return

        logger.info("\n" + "=" * 60)
        logger.info("YOUTUBE FORMAT:")
        logger.info("=" * 60)
        print(OutputFormatter.format_youtube(chapters))

        logger.info("\n" + "=" * 60)
        logger.info("VIMEO FORMAT:")
        logger.info("=" * 60)
        print(OutputFormatter.format_vimeo(chapters))

        logger.info("\n" + "=" * 60)
        logger.info("SPOTIFY/PODCAST FORMAT:")
        logger.info("=" * 60)
        print(OutputFormatter.format_spotify(chapters))

        logger.info("\n" + "=" * 60)
        logger.info("PLAIN TEXT FORMAT:")
        logger.info("=" * 60)
        print(OutputFormatter.format_plain_text(chapters))
