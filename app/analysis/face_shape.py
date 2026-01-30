"""Face shape detection module using MediaPipe Face Mesh landmarks."""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from .utils import Point, get_landmark_point, pixels_to_mm, calculate_iris_diameter


# Key landmark indices for face measurements
FOREHEAD_CENTER = 10  # Top of forehead
CHIN_CENTER = 152     # Bottom of chin
LEFT_CHEEK = 234      # Left side of face
RIGHT_CHEEK = 454     # Right side of face

# Additional landmarks for better face boundary
FOREHEAD_LEFT = 109
FOREHEAD_RIGHT = 338
CHIN_LEFT = 172
CHIN_RIGHT = 397


@dataclass
class FaceShapeResult:
    """Results from face shape detection."""
    # Measurements in pixels
    face_length_px: float
    face_width_px: float
    length_to_width_ratio: float

    # Measurements in mm (estimated via iris calibration)
    face_length_mm: Optional[float]
    face_width_mm: Optional[float]
    iris_diameter_px: Optional[float]

    # Key points for annotation
    forehead_point: Tuple[int, int]
    chin_point: Tuple[int, int]
    left_point: Tuple[int, int]
    right_point: Tuple[int, int]

    # Face shape classification
    face_shape: str  # oval, long, round, heart, square

    def __str__(self) -> str:
        mm_str = f"{self.face_length_mm:.1f}mm" if self.face_length_mm else "N/A"
        return f"Face: {self.face_length_px:.0f}px ({mm_str}), Ratio: {self.length_to_width_ratio:.2f} ({self.face_shape})"


class FaceShapeDetector:
    """Detect and measure face shape using MediaPipe landmarks."""

    def __init__(self):
        self.iris_reference_mm = 12.2  # Average human iris diameter

    def detect(self, landmarks, image_width: int, image_height: int) -> FaceShapeResult:
        """
        Measure face dimensions and classify shape from MediaPipe face landmarks.

        Args:
            landmarks: MediaPipe face landmarks
            image_width: Image width in pixels
            image_height: Image height in pixels

        Returns:
            FaceShapeResult with measurements and classification
        """
        # Get key landmark points
        forehead = get_landmark_point(landmarks, FOREHEAD_CENTER, image_width, image_height)
        chin = get_landmark_point(landmarks, CHIN_CENTER, image_width, image_height)
        left_cheek = get_landmark_point(landmarks, LEFT_CHEEK, image_width, image_height)
        right_cheek = get_landmark_point(landmarks, RIGHT_CHEEK, image_width, image_height)

        # Calculate face length (vertical distance)
        face_length_px = forehead.distance_to(chin)

        # Calculate face width (horizontal distance)
        face_width_px = left_cheek.distance_to(right_cheek)

        # Calculate ratio
        length_to_width_ratio = face_length_px / face_width_px if face_width_px > 0 else 1.0

        # Get iris diameter for calibration
        iris_diameter_px = calculate_iris_diameter(landmarks, image_width, image_height)

        # Convert to mm if iris calibration available
        face_length_mm = pixels_to_mm(face_length_px, iris_diameter_px, self.iris_reference_mm)
        face_width_mm = pixels_to_mm(face_width_px, iris_diameter_px, self.iris_reference_mm)

        # Classify face shape
        face_shape = self._classify_face_shape(length_to_width_ratio, landmarks, image_width, image_height)

        return FaceShapeResult(
            face_length_px=face_length_px,
            face_width_px=face_width_px,
            length_to_width_ratio=length_to_width_ratio,
            face_length_mm=face_length_mm,
            face_width_mm=face_width_mm,
            iris_diameter_px=iris_diameter_px,
            forehead_point=forehead.to_tuple(),
            chin_point=chin.to_tuple(),
            left_point=left_cheek.to_tuple(),
            right_point=right_cheek.to_tuple(),
            face_shape=face_shape,
        )

    def _classify_face_shape(self, ratio: float, landmarks, image_width: int, image_height: int) -> str:
        """
        Classify face shape based on proportions.

        Common ratios:
        - Oval: ~1.5 (considered ideal)
        - Long/Oblong: >1.7
        - Round: <1.35
        - Heart: ~1.5 but wider forehead than jaw
        - Square: ~1.3-1.4 with angular jaw
        """
        # Get additional points for shape analysis
        forehead_left = get_landmark_point(landmarks, FOREHEAD_LEFT, image_width, image_height)
        forehead_right = get_landmark_point(landmarks, FOREHEAD_RIGHT, image_width, image_height)
        chin_left = get_landmark_point(landmarks, CHIN_LEFT, image_width, image_height)
        chin_right = get_landmark_point(landmarks, CHIN_RIGHT, image_width, image_height)

        forehead_width = forehead_left.distance_to(forehead_right)
        jaw_width = chin_left.distance_to(chin_right)

        # Compare forehead to jaw width
        width_ratio = forehead_width / jaw_width if jaw_width > 0 else 1.0

        if ratio > 1.7:
            return "long"
        elif ratio < 1.35:
            if width_ratio > 1.1:
                return "heart"
            else:
                return "round"
        elif ratio < 1.45:
            return "square"
        else:
            if width_ratio > 1.15:
                return "heart"
            else:
                return "oval"
