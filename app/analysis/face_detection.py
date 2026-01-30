"""
Unified face detection using MediaPipe Face Landmarker.

This module provides the core face detection functionality used by all
analysis modules (skin tone, beard, face shape, etc.).
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage
from mediapipe import ImageFormat
from dataclasses import dataclass
from typing import Optional, List, Tuple
from pathlib import Path
import urllib.request
import logging

from ..config import MODELS_DIR, MEDIAPIPE_MIN_DETECTION_CONFIDENCE

logger = logging.getLogger(__name__)

# Model download URL
FACE_LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"


class LandmarkPoint:
    """Adapter for individual landmark point."""
    def __init__(self, normalized_landmark):
        self.x = normalized_landmark.x
        self.y = normalized_landmark.y
        self.z = normalized_landmark.z if hasattr(normalized_landmark, 'z') else 0


class LandmarksAdapter:
    """
    Adapter to make new MediaPipe task API landmarks compatible with old API.

    The new API returns a list of NormalizedLandmark objects directly,
    while the old API had landmarks.landmark[index].x/y/z structure.
    """
    def __init__(self, face_landmarks_list):
        self.landmark = [LandmarkPoint(lm) for lm in face_landmarks_list]


@dataclass
class FaceDetectionResult:
    """Result from face detection."""
    face_detected: bool
    landmarks: Optional[LandmarksAdapter] = None
    image_width: int = 0
    image_height: int = 0
    error_message: Optional[str] = None
    confidence: float = 0.0


def download_model_if_needed():
    """Download the face landmarker model if not present."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        logger.info(f"Downloading face landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, MODEL_PATH)
        logger.info("Model downloaded successfully.")


class FaceDetector:
    """
    MediaPipe-based face detector that provides 478 facial landmarks.

    This is the primary face detection system used throughout the application.
    It detects faces and provides detailed landmark information for subsequent
    analysis (skin tone, beard detection, face shape, etc.).
    """

    _instance = None
    _initialized = False

    def __new__(cls):
        """Singleton pattern - only one instance of detector."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize the face detector with MediaPipe."""
        if FaceDetector._initialized:
            return

        # Download model if needed
        download_model_if_needed()

        # Initialize MediaPipe Face Landmarker
        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

        FaceDetector._initialized = True
        logger.info("FaceDetector initialized with MediaPipe Face Landmarker")

    def detect(self, image: np.ndarray) -> FaceDetectionResult:
        """
        Detect face in image and return landmarks.

        Args:
            image: BGR image array (OpenCV format)

        Returns:
            FaceDetectionResult with landmarks if face found
        """
        if image is None:
            return FaceDetectionResult(
                face_detected=False,
                error_message="No image provided"
            )

        height, width = image.shape[:2]

        # Convert to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb_image)

        # Detect face landmarks
        try:
            detection_result = self.face_landmarker.detect(mp_image)
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            return FaceDetectionResult(
                face_detected=False,
                image_width=width,
                image_height=height,
                error_message=f"Detection failed: {str(e)}"
            )

        if not detection_result.face_landmarks:
            return FaceDetectionResult(
                face_detected=False,
                image_width=width,
                image_height=height,
                error_message="No face detected in image"
            )

        # Get first face landmarks - wrap in adapter for compatibility
        raw_landmarks = detection_result.face_landmarks[0]
        landmarks = LandmarksAdapter(raw_landmarks)

        return FaceDetectionResult(
            face_detected=True,
            landmarks=landmarks,
            image_width=width,
            image_height=height,
            confidence=1.0  # MediaPipe doesn't expose confidence directly
        )

    def detect_from_file(self, image_path: str) -> FaceDetectionResult:
        """
        Detect face from image file.

        Args:
            image_path: Path to image file

        Returns:
            FaceDetectionResult with landmarks if face found
        """
        image = cv2.imread(image_path)
        if image is None:
            return FaceDetectionResult(
                face_detected=False,
                error_message=f"Failed to load image: {image_path}"
            )
        return self.detect(image)

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, 'face_landmarker'):
            self.face_landmarker.close()
            FaceDetector._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def get_face_detector() -> FaceDetector:
    """Get the singleton FaceDetector instance."""
    return FaceDetector()
