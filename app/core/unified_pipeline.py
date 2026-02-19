"""
Unified face analysis pipeline - combines all analysis modules.

This is the main orchestrator that:
1. Detects faces using MediaPipe
2. Runs all analysis modules (glasses, skin tone, beard, face shape)
3. Returns a unified result with all attributes
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass, asdict
from typing import Optional, Tuple
from pathlib import Path

from ..analysis.face_detection import FaceDetector, get_face_detector
from ..analysis.skin_tone import SkinToneClassifier, SkinToneResult
from ..analysis.beard_detector import BeardDetector, BeardResult
from ..analysis.face_shape import FaceShapeDetector, FaceShapeResult
from ..analysis.glasses_detector import GlassesDetector, get_glasses_detector, GlassesResult

logger = logging.getLogger(__name__)


@dataclass
class FaceAttributes:
    """Complete face attributes for matching."""
    # Glasses
    glasses: bool

    # Skin tone (ITA-based, primary for matching)
    skin_tone_ita_index: int  # 0-5 ITA category index for matching
    skin_tone_ita: float
    skin_tone_category: str
    skin_tone_hex: str
    skin_tone_monk: int  # 1-10 (legacy, kept for backwards compatibility)

    # Facial hair
    facial_hair_style: str  # clean, stubble, short, medium, full
    facial_hair_coverage: float
    facial_hair_detected: bool

    # Face shape
    face_shape: str  # oval, long, round, heart, square
    face_length_width_ratio: float

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_matching_dict(self) -> dict:
        """Get attributes needed for target matching."""
        return {
            "glasses": bool(self.glasses),
            "skin_tone_ita_index": int(self.skin_tone_ita_index),
            "skin_tone_monk": int(self.skin_tone_monk),  # legacy
            "facial_hair": str(self.facial_hair_style),
            "face_shape": str(self.face_shape),
        }


@dataclass
class UnifiedAnalysisResult:
    """Complete results from unified face analysis pipeline."""
    # Detection status
    face_detected: bool
    error_message: Optional[str] = None

    # Image info
    image_width: int = 0
    image_height: int = 0

    # Unified attributes (for matching)
    attributes: Optional[FaceAttributes] = None

    # Individual module results
    glasses_result: Optional[GlassesResult] = None
    skin_tone_result: Optional[SkinToneResult] = None
    beard_result: Optional[BeardResult] = None
    face_shape_result: Optional[FaceShapeResult] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON response."""
        result = {
            "face_detected": bool(self.face_detected),
            "error": self.error_message,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
        }

        if self.attributes:
            result["attributes"] = self.attributes.to_dict()

        if self.glasses_result:
            result["glasses"] = {
                "detected": bool(self.glasses_result.glasses_detected),
                "confidence": float(self.glasses_result.confidence),
            }

        if self.skin_tone_result:
            result["skin_tone"] = {
                "category_index": int(self.skin_tone_result.ita_category_index),
                "category": str(self.skin_tone_result.ita_category),
                "ita_angle": float(round(self.skin_tone_result.ita_angle, 2)),
                "hex_color": str(self.skin_tone_result.dominant_color_hex),
                "monk_scale": int(self.skin_tone_result.monk_scale),  # legacy
            }

        if self.beard_result:
            result["beard"] = {
                "detected": bool(self.beard_result.beard_detected),
                "style": str(self.beard_result.style),
                "coverage": float(round(self.beard_result.coverage_percentage, 1)),
            }

        if self.face_shape_result:
            result["face_shape"] = {
                "shape": str(self.face_shape_result.face_shape),
                "ratio": float(round(self.face_shape_result.length_to_width_ratio, 2)),
            }

        return result


class UnifiedPipeline:
    """
    Unified face analysis pipeline.

    Performs face detection once and runs all analysis modules:
    - Glasses detection (CelebA model)
    - Skin tone classification (MediaPipe + ITA)
    - Beard detection (MediaPipe + color analysis)
    - Face shape classification (MediaPipe)
    """

    _instance = None

    def __new__(cls):
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize the pipeline."""
        if self._initialized:
            return

        # Initialize detectors
        self.face_detector = get_face_detector()
        self.glasses_detector = get_glasses_detector()
        self.skin_tone_classifier = SkinToneClassifier()
        self.beard_detector = BeardDetector()
        self.face_shape_detector = FaceShapeDetector()

        self._initialized = True
        logger.info("UnifiedPipeline initialized")

    def analyze(self, image: np.ndarray) -> UnifiedAnalysisResult:
        """
        Analyze a face image and return all attributes.

        Args:
            image: BGR image array (OpenCV format)

        Returns:
            UnifiedAnalysisResult with all detected attributes
        """
        if image is None:
            return UnifiedAnalysisResult(
                face_detected=False,
                error_message="No image provided"
            )

        height, width = image.shape[:2]

        # Step 1: Face detection with MediaPipe
        detection = self.face_detector.detect(image)

        if not detection.face_detected:
            return UnifiedAnalysisResult(
                face_detected=False,
                error_message=detection.error_message,
                image_width=width,
                image_height=height
            )

        landmarks = detection.landmarks

        # Step 2: Run all analysis modules
        # Face shape (also gives us iris diameter for beard mm calculation)
        face_shape_result = self.face_shape_detector.detect(landmarks, width, height)
        iris_diameter_px = face_shape_result.iris_diameter_px

        # Skin tone
        skin_tone_result = self.skin_tone_classifier.detect(image, landmarks)

        # Glasses + Beard detection from single CelebA inference
        face_crop_rgb = self._get_face_crop(image, landmarks, width, height)
        celeba_scores = self.glasses_detector.get_all_scores(face_crop_rgb)

        if celeba_scores is not None:
            glasses_result = self.glasses_detector.result_from_scores(celeba_scores)
            beard_result = self.beard_detector.detect_from_celeba(celeba_scores)
        else:
            glasses_result = self.glasses_detector.detect(face_crop_rgb)
            beard_result = self.beard_detector.detect(image, landmarks, iris_diameter_px)

        # Step 3: Build unified attributes
        # Convert numpy types to native Python types for JSON serialization
        attributes = FaceAttributes(
            glasses=bool(glasses_result.glasses_detected),
            skin_tone_ita_index=int(skin_tone_result.ita_category_index),
            skin_tone_ita=float(skin_tone_result.ita_angle),
            skin_tone_category=str(skin_tone_result.ita_category),
            skin_tone_hex=str(skin_tone_result.dominant_color_hex),
            skin_tone_monk=int(skin_tone_result.monk_scale),
            facial_hair_style=str(beard_result.style),
            facial_hair_coverage=float(beard_result.coverage_percentage),
            facial_hair_detected=bool(beard_result.beard_detected),
            face_shape=str(face_shape_result.face_shape),
            face_length_width_ratio=float(face_shape_result.length_to_width_ratio),
        )

        return UnifiedAnalysisResult(
            face_detected=True,
            image_width=width,
            image_height=height,
            attributes=attributes,
            glasses_result=glasses_result,
            skin_tone_result=skin_tone_result,
            beard_result=beard_result,
            face_shape_result=face_shape_result,
        )

    def _get_face_crop(self, image: np.ndarray, landmarks, width: int, height: int) -> np.ndarray:
        """
        Get a face crop for the glasses detector.

        Uses face bounding box from landmarks with padding.
        """
        from ..analysis.utils import get_landmark_point

        # Get face bounding points
        # Use forehead (10), chin (152), left (234), right (454)
        forehead = get_landmark_point(landmarks, 10, width, height)
        chin = get_landmark_point(landmarks, 152, width, height)
        left = get_landmark_point(landmarks, 234, width, height)
        right = get_landmark_point(landmarks, 454, width, height)

        # Calculate bounding box with padding
        padding = 0.1  # 10% padding
        x_min = max(0, int(left.x - (right.x - left.x) * padding))
        x_max = min(width, int(right.x + (right.x - left.x) * padding))
        y_min = max(0, int(forehead.y - (chin.y - forehead.y) * padding))
        y_max = min(height, int(chin.y + (chin.y - forehead.y) * padding))

        # Crop face
        face_crop = image[y_min:y_max, x_min:x_max]

        # Convert BGR to RGB for the CelebA model
        face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

        return face_crop_rgb

    def analyze_from_file(self, image_path: str) -> UnifiedAnalysisResult:
        """
        Analyze a face from an image file.

        Args:
            image_path: Path to image file

        Returns:
            UnifiedAnalysisResult with all detected attributes
        """
        image = cv2.imread(image_path)
        if image is None:
            return UnifiedAnalysisResult(
                face_detected=False,
                error_message=f"Failed to load image: {image_path}"
            )
        return self.analyze(image)

    def analyze_from_bytes(self, image_bytes: bytes) -> UnifiedAnalysisResult:
        """
        Analyze a face from image bytes.

        Args:
            image_bytes: Image data as bytes

        Returns:
            UnifiedAnalysisResult with all detected attributes
        """
        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            return UnifiedAnalysisResult(
                face_detected=False,
                error_message="Failed to decode image"
            )

        return self.analyze(image)


def get_pipeline() -> UnifiedPipeline:
    """Get the singleton UnifiedPipeline instance."""
    return UnifiedPipeline()
