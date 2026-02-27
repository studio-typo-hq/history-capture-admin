"""
Model Manager - Singleton pattern for keeping all ML models in RAM.

Manages:
- InsightFace models (buffalo_l for detection)
- Face swapper (both inswapper_128 and hyperswap_1c_256 loaded at startup for runtime switching)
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

try:
    import types as _types
    import importlib.util as _il_util

    # Permissive stub for training-only modules not present in older basicsr.
    class _StubModule(_types.ModuleType):
        def __init__(self, name):
            super().__init__(name)
            self.__path__ = []
            self.__package__ = name
        def __getattr__(self, name):
            if name.startswith('__') and name.endswith('__'):
                raise AttributeError(name)
            return type(name, (), {})

    # Only stub training-only loss modules that are genuinely missing.
    for _mod_name in ['basicsr.losses.gan_loss', 'basicsr.losses.basic_loss']:
        if _mod_name not in sys.modules:
            sys.modules[_mod_name] = _StubModule(_mod_name)

    # Helper: create a fake package that skips __init__.py but keeps real __path__
    def _make_fake_package(pkg_name):
        spec = _il_util.find_spec(pkg_name)
        if spec is None:
            raise ImportError(f'{pkg_name} package not found')
        pkg = _types.ModuleType(pkg_name)
        pkg.__package__ = pkg_name
        pkg.__spec__ = spec
        if hasattr(spec, 'submodule_search_locations') and spec.submodule_search_locations:
            pkg.__path__ = list(spec.submodule_search_locations)
        elif spec.origin:
            pkg.__path__ = [os.path.dirname(spec.origin)]
        elif hasattr(sys, '_MEIPASS'):
            pkg.__path__ = [os.path.join(sys._MEIPASS, pkg_name)]
        else:
            raise ImportError(f'Cannot determine {pkg_name} package path')
        sys.modules[pkg_name] = pkg
        return pkg

    # Bypass basicsr/__init__.py — it does `from .archs import *` etc. which
    # triggers directory scanning that crashes in PyInstaller. Creating a fake
    # package with real __path__ lets all submodule imports resolve normally.
    _make_fake_package('basicsr')

    # Now import basicsr.utils (resolves via real __path__, loads normally)
    import basicsr.utils
    import basicsr.utils.download_util as _dl_util
    if not hasattr(_dl_util, 'load_file_from_url'):
        def _load_file_from_url(url, model_dir=None, progress=True, file_name=None):
            from torch.hub import download_url_to_file, get_dir
            hub_dir = get_dir()
            if model_dir is None:
                model_dir = os.path.join(hub_dir, 'checkpoints')
            os.makedirs(model_dir, exist_ok=True)
            if file_name is None:
                file_name = url.split('/')[-1]
            cached_file = os.path.join(model_dir, file_name)
            if not os.path.exists(cached_file):
                download_url_to_file(url, cached_file, progress=progress)
            return cached_file
        _dl_util.load_file_from_url = _load_file_from_url

    # Patch scandir to handle missing directories in PyInstaller builds.
    if hasattr(basicsr.utils, 'scandir'):
        _original_scandir = basicsr.utils.scandir
        def _safe_scandir(dir_path, suffix=None, recursive=False, full_path=False):
            if not os.path.isdir(dir_path):
                return iter([])
            return _original_scandir(dir_path, suffix=suffix, recursive=recursive, full_path=full_path)
        basicsr.utils.scandir = _safe_scandir

    # Bypass gfpgan/__init__.py — same reason as basicsr above.
    for _key in list(sys.modules.keys()):
        if _key.startswith('gfpgan'):
            del sys.modules[_key]
    _make_fake_package('gfpgan')

    # Patch facexlib's load_file_from_url to check bundled weights in PyInstaller
    # builds first, avoiding SSL download errors on Windows.
    # MUST happen BEFORE importing gfpgan.utils, because that triggers
    # facexlib.detection to capture a local ref via `from facexlib.utils import load_file_from_url`.
    import facexlib.utils.misc as _fxl_misc
    _original_fxl_load = _fxl_misc.load_file_from_url

    def _patched_load_file_from_url(url, model_dir=None, progress=True, file_name=None, save_dir=None):
        if hasattr(sys, '_MEIPASS'):
            from urllib.parse import urlparse
            parts = urlparse(url)
            filename = os.path.basename(parts.path)
            if file_name is not None:
                filename = file_name
            search_dir = save_dir or model_dir or ''
            bundled = os.path.join(sys._MEIPASS, search_dir, filename)
            if os.path.exists(bundled):
                return bundled
        return _original_fxl_load(url, model_dir=model_dir, progress=progress, file_name=file_name, save_dir=save_dir)

    _fxl_misc.load_file_from_url = _patched_load_file_from_url
    import facexlib.utils
    facexlib.utils.load_file_from_url = _patched_load_file_from_url

    from gfpgan.utils import GFPGANer

    # Belt-and-suspenders: also patch local references that facexlib.detection
    # and facexlib.parsing captured via `from facexlib.utils import load_file_from_url`.
    import facexlib.detection
    facexlib.detection.load_file_from_url = _patched_load_file_from_url
    import facexlib.parsing
    facexlib.parsing.load_file_from_url = _patched_load_file_from_url

    GFPGAN_AVAILABLE = True
except (ImportError, Exception) as e:
    print(f'GFPGAN not available: {e}')
    logging.getLogger(__name__).warning(f'GFPGAN not available: {e}')
    GFPGAN_AVAILABLE = False

from ..config import (
    MODELS_DIR,
    CELEBA_MODEL_PATH,
    HYPERSWAP_MODEL_PATH,
    INSWAPPER_MODEL_PATH,
    INSIGHTFACE_MODEL_DIR,
    SWAP_MODEL,
    GFPGAN_MODEL_PATH,
    GFPGAN_MODEL_URL,
    FACE_RESTORE,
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
    - Face swapper (both inswapper_128 and hyperswap_1c_256 loaded at startup)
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
        self.inswapper_model = None
        self.hyperswap_model = None
        self.gfpgan_model = None
        self.swap_model_type: str = SWAP_MODEL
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

    def _download_model(self, target_path: str, url: str) -> None:
        """Download a model file from a URL."""
        logger.info(f"Downloading model from {url}...")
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
                f"Failed to download model. "
                f"Please download manually from {url} and place in {os.path.dirname(target_path)}"
            )

    def _download_swapper_model(self, target_path: str, model_type: str) -> None:
        """Download face swapper model from HuggingFace."""
        if model_type == "inswapper":
            url = "https://huggingface.co/ashleykleynhans/inswapper/resolve/main/inswapper_128.onnx"
        else:
            url = "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx"
        self._download_model(target_path, url)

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

        # Load BOTH face swapper models for runtime switching

        # 1. Load inswapper_128
        inswapper_path = str(INSWAPPER_MODEL_PATH)
        if not os.path.exists(inswapper_path):
            logger.info("inswapper_128.onnx not found, downloading...")
            self._download_swapper_model(inswapper_path, "inswapper")

        logger.info("Loading inswapper model...")
        self.inswapper_model = insightface.model_zoo.get_model(
            inswapper_path,
            providers=providers
        )

        # 2. Load hyperswap_1c_256
        hyperswap_path = str(HYPERSWAP_MODEL_PATH)
        if not os.path.exists(hyperswap_path):
            logger.info("hyperswap_1c_256.onnx not found, downloading...")
            self._download_swapper_model(hyperswap_path, "hyperswap")

        logger.info("Loading hyperswap model...")
        self.hyperswap_model = ort.InferenceSession(
            hyperswap_path,
            providers=providers
        )

        self.swap_model_type = SWAP_MODEL

        # 3. Load GFPGAN face restoration model (optional)
        logger.info(f"GFPGAN status: available={GFPGAN_AVAILABLE}, restore_enabled={FACE_RESTORE}, model_exists={GFPGAN_MODEL_PATH.exists()}, model_path={GFPGAN_MODEL_PATH}")
        if FACE_RESTORE and GFPGAN_AVAILABLE:
            try:
                gfpgan_path = str(GFPGAN_MODEL_PATH)
                if not os.path.exists(gfpgan_path):
                    logger.info("GFPGANv1.4.pth not found, downloading...")
                    self._download_model(gfpgan_path, GFPGAN_MODEL_URL)

                logger.info("Loading GFPGAN face restoration model...")
                self.gfpgan_model = GFPGANer(
                    model_path=gfpgan_path,
                    upscale=1,
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=None
                )
                logger.info("GFPGAN model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load GFPGAN model: {e}")
                self.gfpgan_model = None
        elif FACE_RESTORE and not GFPGAN_AVAILABLE:
            logger.warning("FACE_RESTORE enabled but gfpgan package not installed. Skipping.")

        self._loaded = True
        logger.info(f"All models loaded successfully! (Default: {SWAP_MODEL}, GPU: {self.gpu_available})")

    def get_swapper(self, model_type: str):
        """Get the face swapper model by type."""
        if model_type == "inswapper":
            return self.inswapper_model
        return self.hyperswap_model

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
            "inswapper_ready": self.inswapper_model is not None,
            "hyperswap_ready": self.hyperswap_model is not None,
            "swap_model_default": self.swap_model_type,
            "gfpgan_ready": self.gfpgan_model is not None,
            "face_restore_enabled": FACE_RESTORE,
            "inswapper_path_exists": INSWAPPER_MODEL_PATH.exists(),
            "hyperswap_path_exists": HYPERSWAP_MODEL_PATH.exists(),
            "celeba_path_exists": CELEBA_MODEL_PATH.exists(),
            "gfpgan_path_exists": GFPGAN_MODEL_PATH.exists(),
        }


def get_model_manager() -> ModelManager:
    """Get the singleton ModelManager instance."""
    return ModelManager()
