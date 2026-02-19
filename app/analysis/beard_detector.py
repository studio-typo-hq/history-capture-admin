"""Beard detection module using MediaPipe landmarks and color analysis."""

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, Tuple, List

from .utils import Point, get_landmark_point, pixels_to_mm, create_convex_mask
from ..config import (
    BEARD_STYLE_THRESHOLDS,
    BEARD_DETECTION_THRESHOLD,
    CELEBA_BEARD_THRESHOLD,
    CELEBA_NO_BEARD_INDEX,
    CELEBA_MUSTACHE_INDEX,
    CELEBA_GOATEE_INDEX,
)


# Core chin/jaw area for beard detection
BEARD_CORE_LANDMARKS = [
    152,  # Chin center
    148, 176, 149, 150, 136, 172, 58, 132, 93,  # Left lower jaw
    377, 400, 378, 379, 365, 397, 288, 361, 323,  # Right lower jaw
    17, 18, 200, 199, 175,  # Below lower lip
    84, 181, 91, 146, 177, 215, 138,  # Left lower face
    314, 405, 321, 375, 291, 409, 270, 269, 267,  # Right lower face
]


@dataclass
class BeardResult:
    """Results from beard detection."""
    # Detection results
    beard_detected: bool
    confidence: float  # 0-1 confidence score

    # Measurements
    coverage_percentage: float  # Percentage of ROI covered by beard
    beard_length_px: Optional[float]  # Vertical extent of beard
    beard_length_mm: Optional[float]  # Estimated length in mm

    # Classification
    style: str  # clean, stubble, short, medium, full

    # Colors detected
    beard_color_bgr: Optional[Tuple[int, int, int]] = None

    def __str__(self) -> str:
        if not self.beard_detected:
            return "Beard: None detected"
        length_str = f"{self.beard_length_mm:.0f}mm" if self.beard_length_mm else f"{self.beard_length_px:.0f}px" if self.beard_length_px else "N/A"
        return f"Beard: {self.style} ({self.coverage_percentage:.0f}% coverage, {length_str})"


class BeardDetector:
    """Detect and measure facial hair using CelebA model or landmark ROI color analysis."""

    def __init__(self):
        self.iris_reference_mm = 12.2
        # HSV thresholds for dark hair detection
        self.hair_hsv_lower = np.array([0, 0, 0])
        self.hair_hsv_upper = np.array([180, 255, 80])  # Low value = dark

    def detect_from_celeba(self, celeba_scores: np.ndarray) -> BeardResult:
        """
        Detect beard using CelebA model attribute scores.

        Uses No_Beard (inverted), Mustache, and Goatee attributes.

        Args:
            celeba_scores: Array of 40 sigmoid scores from CelebA model.

        Returns:
            BeardResult with detection and classification.
        """
        no_beard = float(celeba_scores[CELEBA_NO_BEARD_INDEX])
        mustache = float(celeba_scores[CELEBA_MUSTACHE_INDEX])
        goatee = float(celeba_scores[CELEBA_GOATEE_INDEX])

        beard_score = max(1.0 - no_beard, mustache, goatee)
        coverage = beard_score * 100.0

        beard_detected = coverage >= CELEBA_BEARD_THRESHOLD
        style = self._classify_style(coverage, None, 0)

        return BeardResult(
            beard_detected=beard_detected,
            confidence=beard_score,
            coverage_percentage=coverage,
            beard_length_px=None,
            beard_length_mm=None,
            style=style,
        )

    def detect(self, image: np.ndarray, landmarks, iris_diameter_px: Optional[float] = None) -> BeardResult:
        """
        Detect beard presence and measure its extent.

        Args:
            image: BGR image
            landmarks: MediaPipe face landmarks
            iris_diameter_px: Iris diameter for mm calibration

        Returns:
            BeardResult with detection and measurements
        """
        height, width = image.shape[:2]

        # Create ROI mask from landmarks
        roi_points = self._get_roi_points(landmarks, width, height)
        roi_mask = self._create_roi_mask(image.shape, roi_points)

        # Get skin color from cheeks (reference for non-beard area)
        skin_color = self._get_skin_reference(image, landmarks, width, height)

        # Detect beard pixels within ROI
        beard_mask = self._detect_beard_pixels(image, roi_mask, skin_color)

        # Calculate coverage
        roi_area = np.sum(roi_mask > 0)
        beard_area = np.sum(beard_mask > 0)
        coverage = (beard_area / roi_area * 100) if roi_area > 0 else 0

        # Determine if beard is present
        beard_detected = coverage > BEARD_DETECTION_THRESHOLD

        # Calculate beard length (vertical extent)
        beard_length_px = None
        beard_length_mm = None
        if beard_detected:
            beard_length_px = self._calculate_beard_length(beard_mask, landmarks, width, height)
            beard_length_mm = pixels_to_mm(beard_length_px, iris_diameter_px, self.iris_reference_mm) if beard_length_px else None

        # Classify style
        style = self._classify_style(coverage, beard_length_px, height)

        # Get dominant beard color
        beard_color = None
        if beard_detected and beard_area > 10:
            beard_pixels = image[beard_mask > 0]
            if len(beard_pixels) > 0:
                beard_color = tuple(map(int, beard_pixels.mean(axis=0)))

        return BeardResult(
            beard_detected=beard_detected,
            confidence=min(coverage / 50, 1.0),  # Normalize confidence
            coverage_percentage=coverage,
            beard_length_px=beard_length_px,
            beard_length_mm=beard_length_mm,
            style=style,
            beard_color_bgr=beard_color,
        )

    def _get_roi_points(self, landmarks, width: int, height: int) -> List[Tuple[int, int]]:
        """Get beard ROI polygon points from landmarks."""
        points = []
        for idx in BEARD_CORE_LANDMARKS:
            try:
                pt = get_landmark_point(landmarks, idx, width, height)
                points.append(pt.to_tuple())
            except (IndexError, AttributeError):
                continue

        # Remove duplicates while preserving order
        seen = set()
        unique_points = []
        for p in points:
            if p not in seen:
                seen.add(p)
                unique_points.append(p)

        return unique_points

    def _create_roi_mask(self, image_shape: Tuple[int, ...], points: List[Tuple[int, int]]) -> np.ndarray:
        """Create binary mask from ROI points."""
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        if len(points) >= 3:
            pts = np.array(points, dtype=np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 255)
        return mask

    def _get_skin_reference(self, image: np.ndarray, landmarks, width: int, height: int) -> Tuple[int, int, int]:
        """Get reference skin color from cheek area."""
        # Sample from cheek landmarks
        cheek_landmarks = [50, 280, 117, 346]  # Left and right cheeks
        colors = []

        for idx in cheek_landmarks:
            try:
                pt = get_landmark_point(landmarks, idx, width, height)
                x, y = int(pt.x), int(pt.y)
                # Sample 5x5 region
                region = image[max(0, y-2):y+3, max(0, x-2):x+3]
                if region.size > 0:
                    colors.append(region.mean(axis=(0, 1)))
            except (IndexError, AttributeError):
                continue

        if colors:
            return tuple(map(int, np.mean(colors, axis=0)))
        return (150, 120, 100)  # Default skin-ish color

    def _detect_beard_pixels(self, image: np.ndarray, roi_mask: np.ndarray, skin_color: Tuple[int, int, int]) -> np.ndarray:
        """Detect beard pixels using color difference from skin."""
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Create masks for different beard detection methods
        beard_mask = np.zeros(image.shape[:2], dtype=np.uint8)

        # Method 1: Dark pixels (low V in HSV)
        dark_mask = cv2.inRange(hsv, self.hair_hsv_lower, self.hair_hsv_upper)

        # Method 2: Color difference from skin reference
        skin_bgr = np.array(skin_color, dtype=np.float32)
        diff = np.abs(image.astype(np.float32) - skin_bgr)
        color_diff = np.sum(diff, axis=2)

        # Pixels significantly different from skin
        diff_threshold = 60
        diff_mask = (color_diff > diff_threshold).astype(np.uint8) * 255

        # Method 3: Texture analysis (beard has higher texture)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Use Laplacian for texture detection
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture = np.abs(laplacian)
        texture_mask = (texture > 15).astype(np.uint8) * 255

        # Combine methods - need dark AND (different from skin OR textured)
        combined = cv2.bitwise_and(dark_mask, cv2.bitwise_or(diff_mask, texture_mask))

        # Apply ROI mask
        beard_mask = cv2.bitwise_and(combined, roi_mask)

        # Clean up with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        beard_mask = cv2.morphologyEx(beard_mask, cv2.MORPH_OPEN, kernel)
        beard_mask = cv2.morphologyEx(beard_mask, cv2.MORPH_CLOSE, kernel)

        return beard_mask

    def _calculate_beard_length(self, beard_mask: np.ndarray, landmarks, width: int, height: int) -> Optional[float]:
        """Calculate vertical extent of beard from chin."""
        if np.sum(beard_mask > 0) == 0:
            return None

        # Get chin point
        chin = get_landmark_point(landmarks, 152, width, height)

        # Find lowest beard pixel
        beard_coords = np.where(beard_mask > 0)
        if len(beard_coords[0]) == 0:
            return None

        max_y = np.max(beard_coords[0])

        # Length is from chin to lowest beard pixel
        length = max_y - chin.y

        # Also consider horizontal spread for fuller beards
        min_x = np.min(beard_coords[1])
        max_x = np.max(beard_coords[1])
        spread = max_x - min_x

        # Return max of vertical length or spread/2
        return max(length, spread / 2) if length > 0 else spread / 3

    def _classify_style(self, coverage: float, length_px: Optional[float], image_height: int) -> str:
        """Classify beard style based on coverage and length."""
        if coverage < BEARD_STYLE_THRESHOLDS["clean"]:
            return "clean"
        elif coverage < BEARD_STYLE_THRESHOLDS["stubble"]:
            return "stubble"
        elif coverage < BEARD_STYLE_THRESHOLDS["short"]:
            return "short"
        elif coverage < BEARD_STYLE_THRESHOLDS["medium"]:
            return "medium"
        else:
            # Check if it's a full/long beard
            if length_px and length_px > image_height * 0.1:
                return "full"
            return "full"
