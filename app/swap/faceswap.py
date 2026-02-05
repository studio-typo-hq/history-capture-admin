"""
Face Swap Module - Core face swapping functionality using InsightFace.

Takes a source face image and a target image, swaps the face from source
onto all detected faces in the target.
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

from ..core.model_manager import get_model_manager

logger = logging.getLogger(__name__)


def get_face_area(face) -> float:
    """Calculate face bounding box area for sorting."""
    bbox = face.bbox  # [x1, y1, x2, y2]
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return width * height


@dataclass
class SwapResult:
    """Result from face swap operation."""
    success: bool
    result_image: Optional[np.ndarray] = None
    result_bytes: Optional[bytes] = None
    error_message: Optional[str] = None
    source_faces_count: int = 0
    target_faces_count: int = 0


class FaceSwapper:
    """
    Face swapping using InsightFace models.

    Uses buffalo_l for face detection and inswapper_128 for face swapping.
    """

    _instance = None

    def __new__(cls):
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize the face swapper."""
        if self._initialized:
            return

        self.model_manager = get_model_manager()
        self._initialized = True
        logger.info("FaceSwapper initialized")

    def swap(
        self,
        source_image: np.ndarray,
        target_image: np.ndarray
    ) -> SwapResult:
        """
        Perform face swap from source to target.

        Args:
            source_image: BGR image with the face to use
            target_image: BGR image where to place the face

        Returns:
            SwapResult with the swapped image
        """
        # Ensure models are loaded
        if not self.model_manager.is_loaded:
            self.model_manager.load_models()

        face_analyzer = self.model_manager.face_analyzer
        face_swapper = self.model_manager.face_swapper

        if face_analyzer is None or face_swapper is None:
            return SwapResult(
                success=False,
                error_message="Models not loaded"
            )

        # Detect faces in both images
        source_faces = face_analyzer.get(source_image)
        target_faces = face_analyzer.get(target_image)

        source_count = len(source_faces)
        target_count = len(target_faces)

        if source_count == 0:
            return SwapResult(
                success=False,
                error_message="No face detected in source image",
                source_faces_count=0,
                target_faces_count=target_count
            )

        if target_count == 0:
            return SwapResult(
                success=False,
                error_message="No face detected in target image",
                source_faces_count=source_count,
                target_faces_count=0
            )

        # Sort source faces by area (largest first) to match MediaPipe behavior
        source_faces_sorted = sorted(source_faces, key=get_face_area, reverse=True)

        # Use largest face from source
        source_face = source_faces_sorted[0]

        # Swap face onto all detected faces in target
        result = target_image.copy()
        for target_face in target_faces:
            result = face_swapper.get(result, target_face, source_face, paste_back=True)

        # Encode result as PNG bytes
        success, buffer = cv2.imencode('.png', result)
        if not success:
            return SwapResult(
                success=False,
                error_message="Failed to encode result image",
                source_faces_count=source_count,
                target_faces_count=target_count
            )

        return SwapResult(
            success=True,
            result_image=result,
            result_bytes=buffer.tobytes(),
            source_faces_count=source_count,
            target_faces_count=target_count
        )

    def swap_from_bytes(
        self,
        source_bytes: bytes,
        target_bytes: bytes
    ) -> SwapResult:
        """
        Perform face swap from image bytes.

        Args:
            source_bytes: Source image bytes (face to use)
            target_bytes: Target image bytes (where to place face)

        Returns:
            SwapResult with the swapped image
        """
        # Decode images
        source_arr = np.frombuffer(source_bytes, np.uint8)
        target_arr = np.frombuffer(target_bytes, np.uint8)

        source_img = cv2.imdecode(source_arr, cv2.IMREAD_COLOR)
        target_img = cv2.imdecode(target_arr, cv2.IMREAD_COLOR)

        if source_img is None:
            return SwapResult(
                success=False,
                error_message="Could not decode source image"
            )

        if target_img is None:
            return SwapResult(
                success=False,
                error_message="Could not decode target image"
            )

        return self.swap(source_img, target_img)

    def swap_from_files(
        self,
        source_path: str,
        target_path: str
    ) -> SwapResult:
        """
        Perform face swap from image files.

        Args:
            source_path: Path to source image
            target_path: Path to target image

        Returns:
            SwapResult with the swapped image
        """
        source_img = cv2.imread(source_path)
        target_img = cv2.imread(target_path)

        if source_img is None:
            return SwapResult(
                success=False,
                error_message=f"Could not load source image: {source_path}"
            )

        if target_img is None:
            return SwapResult(
                success=False,
                error_message=f"Could not load target image: {target_path}"
            )

        return self.swap(source_img, target_img)

    def get_face_count(self, image: np.ndarray) -> int:
        """
        Count faces in an image.

        Args:
            image: BGR image

        Returns:
            Number of faces detected
        """
        if not self.model_manager.is_loaded:
            self.model_manager.load_models()

        if self.model_manager.face_analyzer is None:
            return 0

        faces = self.model_manager.face_analyzer.get(image)
        return len(faces)


def get_face_swapper() -> FaceSwapper:
    """Get the singleton FaceSwapper instance."""
    return FaceSwapper()
