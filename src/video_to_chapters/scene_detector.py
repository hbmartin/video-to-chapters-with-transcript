"""Local (no-API) scene change scoring between video frames.

Scores every adjacent frame pair for free using OpenCV histogram comparison
and scikit-image structural similarity, so an LLM is only needed to describe
the changes at detected boundaries - not to find them.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from loguru import logger
from skimage.metrics import structural_similarity as ssim

# Frames are downscaled before comparison; plenty for scene-change detection
_COMPARISON_WIDTH = 256

# Relative weights of the two change signals
_SSIM_WEIGHT = 0.5
_HISTOGRAM_WEIGHT = 0.5


class SceneDetector:
    """Score visual change between consecutive frames using local image metrics."""

    def _load_grayscale(self, path: Path) -> Optional[np.ndarray]:
        """Load an image as a downscaled grayscale array."""
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.error(f"Could not load image for comparison: {path}")
            return None
        height = max(1, int(img.shape[0] * _COMPARISON_WIDTH / img.shape[1]))
        return cv2.resize(img, (_COMPARISON_WIDTH, height))

    def _histogram_change(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Change score from histogram correlation: 0.0 (identical) to 1.0."""
        hist1 = cv2.calcHist([img1], [0], None, [64], [0, 256])
        hist2 = cv2.calcHist([img2], [0], None, [64], [0, 256])
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        # Correlation is in [-1, 1]; map to change in [0, 1]
        return float(np.clip((1.0 - correlation) / 2.0, 0.0, 1.0))

    def _ssim_change(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Change score from structural similarity: 0.0 (identical) to 1.0."""
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        similarity = ssim(img1, img2)
        # SSIM is in [-1, 1]; treat anything <= 0 as a complete change
        return float(np.clip(1.0 - similarity, 0.0, 1.0))

    def score_pair(self, path1: Path, path2: Path) -> Optional[float]:
        """Score visual change between two frame images.

        Returns a change score from 0.0 (identical) to 1.0 (completely
        different), or None if either image cannot be read.
        """
        img1 = self._load_grayscale(Path(path1))
        img2 = self._load_grayscale(Path(path2))
        if img1 is None or img2 is None:
            return None

        change = (
            _SSIM_WEIGHT * self._ssim_change(img1, img2)
            + _HISTOGRAM_WEIGHT * self._histogram_change(img1, img2)
        )
        return float(np.clip(change, 0.0, 1.0))
