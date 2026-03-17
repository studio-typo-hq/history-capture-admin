"""
Face Swap Module - Core face swapping functionality.

Takes a source face image and a target image, swaps the face from source
onto all detected faces in the target. Supports both inswapper_128 (InsightFace)
and hyperswap_1c_256 (ONNX) models, switchable per-request or via SWAP_MODEL env var.
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

from ..core.model_manager import get_model_manager
from ..config import SWAP_MODEL, FACE_RESTORE

logger = logging.getLogger(__name__)

ARCFACE_128_TEMPLATE = np.array([
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
], dtype=np.float32)

CROP_SIZE = (256, 256)


def get_face_area(face) -> float:
    """Calculate face bounding box area for sorting."""
    bbox = face.bbox  # [x1, y1, x2, y2]
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return width * height


def warp_face(image: np.ndarray, landmarks_5: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Warp and align face using 5-point landmarks and arcface_128 template."""
    template_scaled = ARCFACE_128_TEMPLATE * np.array(CROP_SIZE, dtype=np.float32)
    affine_matrix = cv2.estimateAffinePartial2D(
        landmarks_5.astype(np.float32),
        template_scaled,
        method=cv2.RANSAC,
        ransacReprojThreshold=100
    )[0]
    crop = cv2.warpAffine(
        image, affine_matrix, CROP_SIZE,
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_AREA
    )
    return crop, affine_matrix


def prepare_crop_frame(crop_frame: np.ndarray) -> np.ndarray:
    """Preprocess cropped face for ONNX model input: BGR->RGB, normalize to [-1,1], CHW."""
    crop_frame = crop_frame[:, :, ::-1] / 255.0
    crop_frame = (crop_frame - 0.5) / 0.5
    crop_frame = crop_frame.transpose(2, 0, 1)
    crop_frame = np.expand_dims(crop_frame, axis=0).astype(np.float32)
    return crop_frame


def normalize_crop_frame(crop_frame: np.ndarray) -> np.ndarray:
    """Postprocess ONNX model output: CHW->HWC, denormalize, RGB->BGR, scale to 0-255."""
    crop_frame = crop_frame.transpose(1, 2, 0)
    crop_frame = crop_frame * 0.5 + 0.5
    crop_frame = crop_frame.clip(0, 1)
    crop_frame = (crop_frame[:, :, ::-1] * 255).astype(np.uint8)
    return crop_frame


def create_face_mask() -> np.ndarray:
    """Create a soft box mask for face blending."""
    h, w = CROP_SIZE
    mask = np.zeros((h, w), dtype=np.float32)
    border = int(min(h, w) * 0.08)
    mask[border:h - border, border:w - border] = 1.0
    blur_size = int(min(h, w) * 0.2)
    if blur_size % 2 == 0:
        blur_size += 1
    mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    return mask


def paste_back(
    target_image: np.ndarray,
    crop_frame: np.ndarray,
    crop_mask: np.ndarray,
    affine_matrix: np.ndarray
) -> np.ndarray:
    """Paste the swapped face crop back onto the target image using inverse affine transform."""
    temp_height, temp_width = target_image.shape[:2]
    crop_height, crop_width = crop_frame.shape[:2]

    inverse_matrix = cv2.invertAffineTransform(affine_matrix)

    crop_points = np.array(
        [[0, 0], [crop_width, 0], [crop_width, crop_height], [0, crop_height]],
        dtype=np.float64
    )
    paste_points = cv2.transform(
        crop_points.reshape(1, -1, 2), inverse_matrix
    ).reshape(-1, 2)

    paste_min = np.floor(paste_points.min(axis=0)).astype(int)
    paste_max = np.ceil(paste_points.max(axis=0)).astype(int)

    x1 = max(paste_min[0], 0)
    y1 = max(paste_min[1], 0)
    x2 = min(paste_max[0], temp_width)
    y2 = min(paste_max[1], temp_height)

    paste_width = x2 - x1
    paste_height = y2 - y1

    if paste_width <= 0 or paste_height <= 0:
        return target_image

    paste_matrix = inverse_matrix.copy()
    paste_matrix[0, 2] -= x1
    paste_matrix[1, 2] -= y1

    inverse_mask = cv2.warpAffine(
        crop_mask, paste_matrix, (paste_width, paste_height)
    ).clip(0, 1)
    inverse_mask = np.expand_dims(inverse_mask, axis=-1)

    inverse_frame = cv2.warpAffine(
        crop_frame, paste_matrix, (paste_width, paste_height),
        borderMode=cv2.BORDER_REPLICATE
    )

    result = target_image.copy()
    paste_region = result[y1:y2, x1:x2].astype(np.float32)
    inverse_frame = inverse_frame.astype(np.float32)
    blended = paste_region * (1 - inverse_mask) + inverse_frame * inverse_mask
    result[y1:y2, x1:x2] = blended.astype(target_image.dtype)

    return result


def get_normed_embedding(face) -> np.ndarray:
    """Get L2-normalized face embedding."""
    if hasattr(face, 'normed_embedding') and face.normed_embedding is not None:
        return face.normed_embedding
    embedding = face.embedding
    return embedding / np.linalg.norm(embedding)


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
    Face swapping using InsightFace or HyperSwap model.

    Uses buffalo_l for face detection and either inswapper_128 or
    hyperswap_1c_256 for face swapping (configured via SWAP_MODEL).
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

    def _run_hyperswap(
        self,
        session,
        source_embedding: np.ndarray,
        target_face,
        target_image: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """Run hyperswap on a single target face."""
        crop_frame, affine_matrix = warp_face(target_image, target_face.kps)
        prepared_frame = prepare_crop_frame(crop_frame)

        face_swapper_inputs = {}
        for inp in session.get_inputs():
            if inp.name == 'source':
                face_swapper_inputs[inp.name] = source_embedding
            elif inp.name == 'target':
                face_swapper_inputs[inp.name] = prepared_frame

        output = session.run(None, face_swapper_inputs)[0][0]

        swapped_frame = normalize_crop_frame(output)
        result = paste_back(target_image, swapped_frame, mask, affine_matrix)

        return result

    def swap(
        self,
        source_image: np.ndarray,
        target_image: np.ndarray,
        swap_model: Optional[str] = None,
        face_restore: Optional[bool] = None
    ) -> SwapResult:
        """
        Perform face swap from source to target.

        Args:
            source_image: BGR image with the face to use
            target_image: BGR image where to place the face
            swap_model: Which model to use ('inswapper' or 'hyperswap'). Defaults to SWAP_MODEL config.
            face_restore: Whether to apply GFPGAN face restoration. Defaults to FACE_RESTORE config.

        Returns:
            SwapResult with the swapped image
        """
        if not self.model_manager.is_loaded:
            self.model_manager.load_models()

        model_type = swap_model if swap_model in ('inswapper', 'hyperswap') else SWAP_MODEL
        print(f'[FaceSwap] Using {model_type} model')

        face_analyzer = self.model_manager.face_analyzer
        face_swapper = self.model_manager.get_swapper(model_type)

        if face_analyzer is None or face_swapper is None:
            return SwapResult(
                success=False,
                error_message="Models not loaded"
            )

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

        source_faces_sorted = sorted(source_faces, key=get_face_area, reverse=True)
        source_face = source_faces_sorted[0]

        target_faces_sorted = sorted(target_faces, key=get_face_area, reverse=True)
        target_face = target_faces_sorted[0]

        result = target_image.copy()

        if model_type == "inswapper":
            result = face_swapper.get(result, target_face, source_face, paste_back=True)
        else:
            source_embedding = get_normed_embedding(source_face).reshape(1, -1).astype(np.float32)
            mask = create_face_mask()
            result = self._run_hyperswap(face_swapper, source_embedding, target_face, result, mask)

        # Face restoration with GFPGAN
        should_restore = face_restore if face_restore is not None else FACE_RESTORE
        if should_restore:
            gfpgan = self.model_manager.gfpgan_model
            if gfpgan is not None:
                try:
                    _, _, restored_img = gfpgan.enhance(
                        result,
                        has_aligned=False,
                        only_center_face=False,
                        paste_back=True
                    )
                    if restored_img is not None:
                        result = restored_img
                        logger.debug("Face restoration applied successfully")
                except Exception as e:
                    logger.warning(f"Face restoration failed, using unrestored result: {e}")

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
        target_bytes: bytes,
        swap_model: Optional[str] = None,
        face_restore: Optional[bool] = None
    ) -> SwapResult:
        """
        Perform face swap from image bytes.

        Args:
            source_bytes: Source image bytes (face to use)
            target_bytes: Target image bytes (where to place face)
            swap_model: Which model to use ('inswapper' or 'hyperswap'). Defaults to SWAP_MODEL config.
            face_restore: Whether to apply GFPGAN face restoration. Defaults to FACE_RESTORE config.

        Returns:
            SwapResult with the swapped image
        """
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

        return self.swap(source_img, target_img, swap_model=swap_model, face_restore=face_restore)

    def swap_from_files(
        self,
        source_path: str,
        target_path: str,
        swap_model: Optional[str] = None,
        face_restore: Optional[bool] = None
    ) -> SwapResult:
        """
        Perform face swap from image files.

        Args:
            source_path: Path to source image
            target_path: Path to target image
            swap_model: Which model to use ('inswapper' or 'hyperswap'). Defaults to SWAP_MODEL config.
            face_restore: Whether to apply GFPGAN face restoration. Defaults to FACE_RESTORE config.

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

        return self.swap(source_img, target_img, swap_model=swap_model, face_restore=face_restore)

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
