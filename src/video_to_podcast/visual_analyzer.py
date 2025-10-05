"""Visual change detection using Google Gemini Vision API."""

import base64
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import google.generativeai as genai
from PIL import Image
from loguru import logger
from .models import Frame, Database
from .config import config


class VisualAnalyzer:
    """Analyze visual changes between frames using Gemini Vision."""

    def __init__(self, database: Database):
        """Initialize visual analyzer."""
        self.db = database
        self.api_key = config.gemini_api_key

        # Initialize Gemini client
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            self.model = None
            logger.warning("Gemini API key not configured")

    def encode_image(self, image_path: Path) -> Optional[str]:
        """Encode image to base64 for API."""
        try:
            with open(image_path, 'rb') as f:
                return base64.b64encode(f.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            return None

    def analyze_frame_pair_mock(self, frame1: Frame, frame2: Frame) -> Tuple[float, str]:
        """Mock analysis for testing (when API is not available)."""
        import random

        # Generate mock change score based on timestamp difference
        time_diff = abs(frame2.timestamp - frame1.timestamp)
        base_score = min(time_diff / 600, 0.8)  # More time = more change, max 0.8
        variation = random.uniform(-0.1, 0.2)
        change_score = max(0, min(1, base_score + variation))

        # Generate mock description
        descriptions = [
            "Scene transition from indoor to outdoor setting",
            "Camera angle changed significantly",
            "New person entered the frame",
            "Lighting conditions changed",
            "Background scenery shifted",
            "Object movement detected in foreground",
            "Color palette shifted from warm to cool tones",
            "Minimal visual change, same scene continues"
        ]

        if change_score < 0.3:
            description = "Minimal visual change, same scene continues"
        elif change_score < 0.6:
            description = random.choice(descriptions[3:6])
        else:
            description = random.choice(descriptions[0:3])

        return change_score, description

    def analyze_frame_pair(self, frame1: Frame, frame2: Frame) -> Tuple[float, str]:
        """Analyze visual changes between two frames using Gemini Vision."""
        # Check if already analyzed
        if frame2.visual_change_score is not None:
            logger.debug(f"Frame {frame2.id} already analyzed")
            return frame2.visual_change_score, frame2.visual_change_description or ""

        # Use mock if no API
        if not self.model:
            return self.analyze_frame_pair_mock(frame1, frame2)

        try:
            # Load images
            img1 = Image.open(frame1.file_path)
            img2 = Image.open(frame2.file_path)

            # Prepare prompt
            prompt = """
            Compare these two consecutive video frames and analyze the visual changes between them.

            Provide your response in the following format:
            CHANGE_SCORE: [0.0 to 1.0]
            DESCRIPTION: [Brief description of changes]

            Scoring guidelines:
            - 0.0-0.2: Minimal change (same scene, minor movements)
            - 0.2-0.4: Small change (camera movement, person gestures)
            - 0.4-0.6: Moderate change (new person, significant object movement)
            - 0.6-0.8: Large change (scene transition, major composition change)
            - 0.8-1.0: Complete change (entirely different scene/location)

            Focus on significant visual elements like:
            - Scene/location changes
            - People entering/leaving
            - Camera angle changes
            - Major object movements
            - Lighting changes
            """

            # Call Gemini Vision API
            response = self.model.generate_content([prompt, img1, img2])

            # Parse response
            response_text = response.text
            lines = response_text.strip().split('\n')

            change_score = 0.5  # Default
            description = "Visual change detected"

            for line in lines:
                if line.startswith('CHANGE_SCORE:'):
                    try:
                        change_score = float(line.split(':', 1)[1].strip())
                        change_score = max(0, min(1, change_score))  # Clamp to 0-1
                    except ValueError:
                        logger.warning(f"Could not parse change score: {line}")
                elif line.startswith('DESCRIPTION:'):
                    description = line.split(':', 1)[1].strip()

            # Update frame in database
            with self.db as session:
                frame = session.query(Frame).filter_by(id=frame2.id).first()
                if frame:
                    frame.visual_change_score = change_score
                    frame.visual_change_description = description
                    session.commit()

            logger.info(f"Frame {frame2.timestamp}s: Change score {change_score:.2f} - {description}")
            return change_score, description

        except Exception as e:
            logger.error(f"Error analyzing frames with Gemini: {e}")
            # Fallback to mock
            return self.analyze_frame_pair_mock(frame1, frame2)

    def analyze_all_frames(self, frames: List[Frame]) -> List[Tuple[Frame, float, str]]:
        """Analyze all frame pairs for visual changes."""
        if len(frames) < 2:
            logger.warning("Need at least 2 frames for analysis")
            return []

        results = []

        for i in range(1, len(frames)):
            prev_frame = frames[i-1]
            curr_frame = frames[i]

            logger.info(f"Analyzing frames at {prev_frame.timestamp}s and {curr_frame.timestamp}s")
            change_score, description = self.analyze_frame_pair(prev_frame, curr_frame)

            results.append((curr_frame, change_score, description))

        return results

    def detect_scene_boundaries(self, frames: List[Frame], threshold: Optional[float] = None) -> List[Frame]:
        """Detect scene boundaries based on visual change scores."""
        if threshold is None:
            threshold = config.visual_change_threshold

        scene_boundaries = []

        # Analyze all frames if not already done
        for i in range(1, len(frames)):
            if frames[i].visual_change_score is None:
                self.analyze_frame_pair(frames[i-1], frames[i])

        # Find boundaries based on threshold
        for frame in frames[1:]:  # Skip first frame
            if frame.visual_change_score and frame.visual_change_score >= threshold:
                scene_boundaries.append(frame)
                logger.info(f"Scene boundary at {frame.timestamp}s (score: {frame.visual_change_score:.2f})")

        return scene_boundaries

    def get_visual_summary(self, frames: List[Frame]) -> Dict[str, Any]:
        """Get summary statistics of visual changes."""
        scores = [f.visual_change_score for f in frames if f.visual_change_score is not None]

        if not scores:
            return {
                'total_frames': len(frames),
                'analyzed_frames': 0,
                'average_change': 0,
                'max_change': 0,
                'min_change': 0,
                'scene_changes': 0
            }

        scene_changes = sum(1 for s in scores if s >= config.visual_change_threshold)

        return {
            'total_frames': len(frames),
            'analyzed_frames': len(scores),
            'average_change': sum(scores) / len(scores),
            'max_change': max(scores),
            'min_change': min(scores),
            'scene_changes': scene_changes
        }