"""Database models for video chapter generation."""

from datetime import UTC, datetime

from loguru import logger
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


class Video(Base):
    """Video file record."""

    __tablename__ = "videos"

    id = Column(Integer, primary_key=True)
    file_path = Column(String, nullable=False)
    file_name = Column(String, nullable=False)
    duration = Column(Float)  # in seconds
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    processed_at = Column(DateTime)

    # Relationships
    transcript = relationship("Transcript", back_populates="video", uselist=False)
    frames = relationship("Frame", back_populates="video")
    chapters = relationship("Chapter", back_populates="video")


class Transcript(Base):
    """Audio transcript record."""

    __tablename__ = "transcripts"

    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    file_path = Column(String, nullable=False)  # Path to transcript file
    text = Column(Text)  # Full text for quick access
    assemblyai_id = Column(String)  # AssemblyAI transcript ID
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))

    # Relationships
    video = relationship("Video", back_populates="transcript")


class Frame(Base):
    """Extracted video frame for visual analysis."""

    __tablename__ = "frames"

    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    timestamp = Column(Float, nullable=False)  # in seconds
    file_path = Column(String, nullable=False)  # Path to extracted frame image
    visual_change_score = Column(Float)  # 0-1 score from AI
    visual_change_description = Column(Text)  # AI description of changes
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))

    # Relationships
    video = relationship("Video", back_populates="frames")


class Chapter(Base):
    """Generated video chapter."""

    __tablename__ = "chapters"

    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    chapter_number = Column(Integer, nullable=False)
    start_time = Column(Float, nullable=False)  # in seconds
    end_time = Column(Float)  # in seconds
    title = Column(String, nullable=False)
    summary = Column(Text, nullable=False)
    transcript_segment = Column(Text)  # Relevant transcript portion
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))

    # Relationships
    video = relationship("Video", back_populates="chapters")

    @property
    def timestamp_formatted(self):
        """Format timestamp as HH:MM:SS."""
        hours = int(self.start_time // 3600)
        minutes = int((self.start_time % 3600) // 60)
        seconds = int(self.start_time % 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"


class Database:
    """Database connection and session manager."""

    def __init__(self, db_path: str = "video_chapters.db"):
        """Initialize database connection."""
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        self.SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, expire_on_commit=False, bind=self.engine
        )

    def create_tables(self):
        """Create all database tables."""
        Base.metadata.create_all(bind=self.engine)
        logger.info(f"Database tables created at {self.db_path}")

    def get_session(self):
        """Get database session."""
        return self.SessionLocal()

    def __enter__(self):
        """Context manager entry."""
        self.session = self.get_session()
        return self.session

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if exc_type:
            self.session.rollback()
        else:
            self.session.commit()
        self.session.close()
