"""
Model Manager - Singleton pattern for keeping all ML models in RAM.

Manages:
- InsightFace models (buffalo_l for detection)
- HyperSwap face swapper (hyperswap_1c_256 via ONNX Runtime)
- CelebA model (for glasses detection)
- MediaPipe model (downloaded automatically)

Supports GPU (CUDA) with automatic CPU fallback.
"""

import os
import sys
import logging
from typing import Optional
from pathlib import Path
import urllib.request

import onnxruntime as ort

from ..config import (
    MODELS_DIR,
    CELEBA_MODEL_PATH,
    HYPERSWAP_MODEL_PATH,
    INSIGHTFACE_MODEL_DIR,
)

logger = logging.getLogger(__name__)


def get_bundled_path() -> Optional[str]:
    """Get PyInstaller bundle path if running as executable."""
    if hasattr(sys, '_MEIPASS'):
        return sys._MEIPASS
    return None


class ModelManager:
    """
    Singleton model manager - keeps all models in RAM.

    Manages:
    - InsightFace face analyzer (buffalo_l)
    - HyperSwap face swapper (hyperswap_1c_256 via ONNX Runtime)
    - CelebA model (glasses detection) - loaded separately by GlassesDetector
    - MediaPipe model - loaded separately by FaceDetector
    """

    _instance: Optional['ModelManager'] = None
    _initialized: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if ModelManager._initialized:
            return

        self.face_analyzer = None
        self.face_swapper = None
        self.gpu_available = False
        self._loaded = False

        # Ensure models directory exists
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        ModelManager._initialized = True
        logger.info("ModelManager initialized")

    def _get_providers(self) -> list:
        """Determine available execution providers with GPU preference."""
        available = ort.get_available_providers()
        logger.info(f"Available ONNX providers: {available}")

        # Prefer CUDA, fallback to CPU
        if 'CUDAExecutionProvider' in available:
            self.gpu_available = True
            return ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            self.gpu_available = False
            return ['CPUExecutionProvider']

    def _download_swapper_model(self, target_path: str) -> None:
        """Download hyperswap model from HuggingFace."""
        url = "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx"
        logger.info(f"Downloading hyperswap model from {url}...")
        logger.info("This may take a few minutes on first run...")

        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, downloaded * 100 / total_size)
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                print(f"\rDownloading: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="", flush=True)

        try:
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            urllib.request.urlretrieve(url, target_path, show_progress)
            print()  # New line after progress
            logger.info("Download complete!")
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise RuntimeError(
                f"Failed to download hyperswap_1c_256.onnx. "
                f"Please download manually from {url} and place in {os.path.dirname(target_path)}"
            )

    def load_models(self) -> None:
        """Load InsightFace models into memory."""
        if self._loaded:
            logger.info("Models already loaded, reusing from RAM")
            return

        import insightface
        from insightface.app import FaceAnalysis

        providers = self._get_providers()
        logger.info(f"Loading models with providers: {providers}")

        # Load face analyzer (buffalo_l includes detection + recognition)
        logger.info("Loading face analyzer (buffalo_l)...")

        # Check if we have a custom InsightFace root
        insightface_root = str(INSIGHTFACE_MODEL_DIR) if INSIGHTFACE_MODEL_DIR.exists() else None

        if insightface_root:
            logger.info(f"Using InsightFace models from: {insightface_root}")
            self.face_analyzer = FaceAnalysis(
                name='buffalo_l',
                root=insightface_root,
                providers=providers,
                allowed_modules=['detection', 'landmark_2d_106', 'recognition']
            )
        else:
            # Let InsightFace download to default location
            self.face_analyzer = FaceAnalysis(
                name='buffalo_l',
                providers=providers,
                allowed_modules=['detection', 'landmark_2d_106', 'recognition']
            )

        # ctx_id: 0 for GPU, -1 for CPU
        ctx_id = 0 if self.gpu_available else -1
        self.face_analyzer.prepare(ctx_id=ctx_id, det_size=(640, 640))

        logger.info(f"Face analyzer loaded with {len(self.face_analyzer.models)} models")

        # Load hyperswap model via ONNX Runtime
        swapper_path = str(HYPERSWAP_MODEL_PATH)

        if not os.path.exists(swapper_path):
            logger.info("hyperswap_1c_256.onnx not found, downloading...")
            self._download_swapper_model(swapper_path)

        logger.info("Loading hyperswap model...")
        self.face_swapper = ort.InferenceSession(
            swapper_path,
            providers=providers
        )

        self._loaded = True
        logger.info(f"All models loaded successfully! (GPU: {self.gpu_available})")

    @property
    def is_loaded(self) -> bool:
        """Check if models are loaded."""
        return self._loaded

    def get_status(self) -> dict:
        """Get model loading status."""
        return {
            "loaded": self._loaded,
            "gpu_available": self.gpu_available,
            "face_analyzer_ready": self.face_analyzer is not None,
            "face_swapper_ready": self.face_swapper is not None,
            "hyperswap_path_exists": HYPERSWAP_MODEL_PATH.exists(),
            "celeba_path_exists": CELEBA_MODEL_PATH.exists(),
        }


def get_model_manager() -> ModelManager:
    """Get the singleton ModelManager instance."""
    return ModelManager()
