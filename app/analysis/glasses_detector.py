"""
Glasses detection module using CelebA-trained model.

This module detects whether a person is wearing eyeglasses using
a pre-trained CelebA model (attribute index 15).
"""
import os
import logging
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from ..config import CELEBA_MODEL_PATH, CELEBA_MODEL_INPUT_SIZE, EYEGLASSES_THRESHOLD, CELEBA_MODEL_DIR

logger = logging.getLogger(__name__)


@dataclass
class GlassesResult:
    """Results from glasses detection."""
    glasses_detected: bool
    confidence: float  # 0-1 score
    raw_score: float  # Raw sigmoid score

    def __str__(self) -> str:
        status = "Yes" if self.glasses_detected else "No"
        return f"Glasses: {status} (confidence: {self.confidence:.2f})"


class GlassesDetector:
    """
    Detects eyeglasses using a CelebA-trained deep learning model.

    Uses attribute index 15 (Eyeglasses) from the CelebA model output.
    """

    # CelebA attribute index for eyeglasses
    EYEGLASSES_INDEX = 15

    _instance = None
    _initialized = False

    def __new__(cls):
        """Singleton pattern - only one instance of detector."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize the glasses detector."""
        if GlassesDetector._initialized:
            return

        self.model_path = str(CELEBA_MODEL_PATH)
        self.input_size = CELEBA_MODEL_INPUT_SIZE
        self.threshold = EYEGLASSES_THRESHOLD
        self._model = None
        self._model_loaded = False
        self._use_tfsm = False
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

        GlassesDetector._initialized = True
        logger.info("GlassesDetector initialized")

    def _load_model(self):
        """Lazy load the Keras model."""
        if self._model is not None:
            return self._model

        try:
            import tensorflow as tf

            # First try the SavedModel format (more compatible)
            saved_model_path = os.path.join(str(CELEBA_MODEL_DIR), "model_face_net_files")
            if os.path.exists(saved_model_path):
                logger.info(f"Loading CelebA model from SavedModel: {saved_model_path}")
                self._model = tf.keras.layers.TFSMLayer(
                    saved_model_path,
                    call_endpoint='serving_default'
                )
                self._model_loaded = True
                self._use_tfsm = True
                logger.info("CelebA model loaded successfully (TFSMLayer)")
            elif os.path.exists(self.model_path):
                # Fall back to H5 format
                logger.info(f"Loading CelebA model from H5: {self.model_path}")
                self._model = tf.keras.models.load_model(
                    self.model_path,
                    compile=False,
                    safe_mode=False
                )
                self._model_loaded = True
                self._use_tfsm = False
                logger.info("CelebA model loaded successfully (H5)")
            else:
                logger.warning(f"Model file not found: {self.model_path}")
                logger.warning("Using mock predictions. Download model to enable real detection.")
                self._model = None
                self._model_loaded = False

        except Exception as e:
            logger.error(f"Failed to load CelebA model: {e}")
            self._model = None
            self._model_loaded = False

        return self._model

    def _preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess face image for model input.

        Args:
            face_image: RGB face image as numpy array.

        Returns:
            Preprocessed image ready for model inference.
        """
        from PIL import Image

        # Convert to PIL Image for resizing
        if isinstance(face_image, np.ndarray):
            pil_image = Image.fromarray(face_image.astype('uint8'))
        else:
            pil_image = face_image

        # Resize to model input size
        pil_image = pil_image.resize(self.input_size, Image.BILINEAR)

        # Convert to numpy uint8 for CLAHE
        img_array = np.array(pil_image, dtype=np.uint8)

        # Apply CLAHE on L channel to normalize lighting/skin tone
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        lab = cv2.merge([l, a, b])
        img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # Normalize to [0, 1]
        img_array = img_array.astype(np.float32) / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def detect(self, face_image: np.ndarray) -> GlassesResult:
        """
        Detect if a face is wearing glasses.

        Args:
            face_image: RGB face image as numpy array.

        Returns:
            GlassesResult with detection results.
        """
        model = self._load_model()

        if model is None or not self._model_loaded:
            # Return mock prediction if model not available
            return self._mock_detect()

        try:
            import tensorflow as tf

            # Preprocess image
            processed = self._preprocess(face_image)

            # Run inference - handle both TFSMLayer and regular model
            if self._use_tfsm:
                # TFSMLayer returns a dict with output tensor names
                predictions = model(tf.constant(processed))
                # Get the output - usually named 'dense_1' or similar
                if isinstance(predictions, dict):
                    # Find the output key
                    output_key = list(predictions.keys())[0]
                    raw_output = predictions[output_key].numpy()[0]
                else:
                    raw_output = predictions.numpy()[0]
            else:
                predictions = model.predict(processed, verbose=0)
                raw_output = predictions[0]

            # Apply sigmoid if raw logits
            if raw_output.max() > 1 or raw_output.min() < 0:
                scores = 1 / (1 + np.exp(-raw_output))
            else:
                scores = raw_output

            # Get glasses score
            if len(scores) > self.EYEGLASSES_INDEX:
                raw_score = float(scores[self.EYEGLASSES_INDEX])
            else:
                raw_score = 0.5

            # Determine detection
            glasses_detected = raw_score > self.threshold

            # Confidence is how far from threshold
            if glasses_detected:
                confidence = (raw_score - self.threshold) / (1 - self.threshold)
            else:
                confidence = (self.threshold - raw_score) / self.threshold

            return GlassesResult(
                glasses_detected=glasses_detected,
                confidence=min(confidence, 1.0),
                raw_score=raw_score
            )

        except Exception as e:
            logger.error(f"Glasses detection error: {e}")
            return self._mock_detect()

    def _mock_detect(self) -> GlassesResult:
        """
        Return mock detection when model is not available.
        """
        import random

        raw_score = random.random()
        glasses_detected = raw_score > 0.5

        return GlassesResult(
            glasses_detected=glasses_detected,
            confidence=abs(raw_score - 0.5) * 2,
            raw_score=raw_score
        )

    def result_from_scores(self, scores: np.ndarray) -> GlassesResult:
        """Build GlassesResult from pre-computed CelebA scores (avoids double inference)."""
        if len(scores) > self.EYEGLASSES_INDEX:
            raw_score = float(scores[self.EYEGLASSES_INDEX])
        else:
            raw_score = 0.5

        glasses_detected = raw_score > self.threshold

        if glasses_detected:
            confidence = (raw_score - self.threshold) / (1 - self.threshold)
        else:
            confidence = (self.threshold - raw_score) / self.threshold

        return GlassesResult(
            glasses_detected=glasses_detected,
            confidence=min(confidence, 1.0),
            raw_score=raw_score
        )

    def get_all_scores(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """Run CelebA model inference and return all 40 sigmoid attribute scores."""
        model = self._load_model()
        if model is None or not self._model_loaded:
            return None

        try:
            import tensorflow as tf

            processed = self._preprocess(face_image)

            if self._use_tfsm:
                predictions = model(tf.constant(processed))
                if isinstance(predictions, dict):
                    output_key = list(predictions.keys())[0]
                    raw_output = predictions[output_key].numpy()[0]
                else:
                    raw_output = predictions.numpy()[0]
            else:
                predictions = model.predict(processed, verbose=0)
                raw_output = predictions[0]

            if raw_output.max() > 1 or raw_output.min() < 0:
                scores = 1 / (1 + np.exp(-raw_output))
            else:
                scores = raw_output

            return scores

        except Exception as e:
            logger.error(f"CelebA score extraction error: {e}")
            return None

    @property
    def is_model_loaded(self) -> bool:
        """Check if the model is loaded."""
        self._load_model()
        return self._model_loaded


def get_glasses_detector() -> GlassesDetector:
    """Get the singleton GlassesDetector instance."""
    return GlassesDetector()
