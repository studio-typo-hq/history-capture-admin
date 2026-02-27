"""
Upscaler Engine - Core upscaling and face enhancement functionality.

Supports two modes:
  Mode A (face_only): Detect face, crop with padding, upscale crop, downscale back,
                       blend into original using elliptical feathered mask.
  Mode B (full_image): Upscale entire image, detect face in upscaled result,
                        apply boundary smoothing around face region.

Models are loaded via spandrel (SR models) or gfpgan (face restoration).
"""

import time
import logging
import urllib.request
from pathlib import Path
from typing import Optional, Any

import cv2
import numpy as np

from ..config import UPSCALER_MODELS_DIR, UPSCALE_RESULTS_DIR

from .models_config import UPSCALER_MODELS, UpscalerModelInfo, DEFAULT_MODEL_ORDER

logger = logging.getLogger(__name__)

FACE_PAD_RATIO = 0.4
FACE_INPUT_SIZE = 128

def _ensure_dirs():
    UPSCALER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    UPSCALE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def download_model(info: UpscalerModelInfo) -> Path:
    """Download a model file if it doesn't exist. Returns the local path."""
    _ensure_dirs()
    local_path = UPSCALER_MODELS_DIR / info.filename
    if local_path.exists():
        return local_path

    logger.info(f"Downloading {info.display_name} from {info.url}...")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb_down = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r  Downloading {info.display_name}: {pct:.0f}% ({mb_down:.1f}/{mb_total:.1f} MB)", end="", flush=True)

    try:
        urllib.request.urlretrieve(info.url, str(local_path), _progress)
        print()
        logger.info(f"Downloaded {info.display_name}")
    except Exception as e:
        if local_path.exists():
            local_path.unlink()
        logger.error(f"Failed to download {info.display_name}: {e}")
        raise RuntimeError(f"Failed to download {info.display_name}: {e}")

    return local_path


def _load_spandrel_model(model_path: Path):
    """Load a super-resolution model via spandrel."""
    import torch
    from spandrel import ModelLoader, ImageModelDescriptor

    t_total = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    model = ModelLoader().load_from_file(str(model_path))
    assert isinstance(model, ImageModelDescriptor), f"Expected ImageModelDescriptor, got {type(model)}"
    logger.info(f"[LOAD step 1] Load model from file — {time.time() - t0:.3f}s")

    t0 = time.time()
    model = model.to(device).eval()
    logger.info(f"[LOAD step 2] Move to device ({device}) — {time.time() - t0:.3f}s")

    logger.info(f"[LOAD total] Model loaded on {device} — {time.time() - t_total:.3f}s")
    return model, device


def _run_spandrel(model, device, image: np.ndarray) -> np.ndarray:
    """Run a spandrel model on a BGR image. Returns BGR output."""
    import torch

    h, w = image.shape[:2]
    logger.info(f"[INFER] Input image: {w}x{h}")
    t_total = time.time()

    t0 = time.time()
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    logger.info(f"[INFER step 1] BGR→RGB + tensor creation + to({device}) — {time.time() - t0:.3f}s")

    t0 = time.time()
    with torch.no_grad():
        output = model(tensor)
    logger.info(f"[INFER step 2] Model inference — {time.time() - t0:.3f}s")

    t0 = time.time()
    output_np = output.squeeze(0).permute(1, 2, 0).cpu().clamp(0, 1).numpy()
    output_bgr = cv2.cvtColor((output_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    oh, ow = output_bgr.shape[:2]
    logger.info(f"[INFER step 3] Tensor→numpy→BGR ({ow}x{oh}) — {time.time() - t0:.3f}s")

    logger.info(f"[INFER total] {w}x{h} → {ow}x{oh} — {time.time() - t_total:.3f}s")
    return output_bgr


def _load_model_for_info(info: UpscalerModelInfo, model_path: Path) -> Any:
    """Load a model based on its engine type. Returns the loaded model object."""
    if info.engine == "gfpgan":
        return _load_gfpgan_model(model_path)
    return _load_spandrel_model(model_path)


def _run_model(info: UpscalerModelInfo, loaded_model: Any, image: np.ndarray) -> np.ndarray:
    """Run a loaded model on a BGR image. Returns BGR output."""
    if info.engine == "gfpgan":
        return _run_gfpgan(loaded_model, image)
    model, device = loaded_model
    return _run_spandrel(model, device, image)


def _cleanup_model(loaded_model: Any) -> None:
    """Free GPU memory after model use."""
    import torch
    del loaded_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()



try:
    from gfpgan import GFPGANer
    GFPGAN_AVAILABLE = True
except ImportError:
    GFPGAN_AVAILABLE = False
    logger.warning("gfpgan not installed — GFPGAN model will be unavailable. "
                   "Install with: pip install gfpgan basicsr facexlib (requires Python <3.13)")


def _load_gfpgan_model(model_path: Path):
    """Load GFPGAN face restorer."""
    if not GFPGAN_AVAILABLE:
        raise RuntimeError("gfpgan package not installed")
    t0 = time.time()
    restorer = GFPGANer(
        model_path=str(model_path),
        upscale=2,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
    )
    logger.info(f"[LOAD] GFPGAN loaded — {time.time() - t0:.3f}s")
    return restorer


def _run_gfpgan(restorer, image: np.ndarray) -> np.ndarray:
    """Run GFPGAN on a BGR image. Returns BGR output."""
    h, w = image.shape[:2]
    logger.info(f"[GFPGAN] Running on {w}x{h} image...")
    t0 = time.time()
    _, _, output = restorer.enhance(image, has_aligned=False, only_center_face=False, paste_back=True)
    logger.info(f"[GFPGAN] Inference done — {time.time() - t0:.3f}s")
    return output


_face_analyzer = None


def _get_face_analyzer():
    """Get a face analyzer for detection only, avoiding the heavy ModelManager."""
    global _face_analyzer
    if _face_analyzer is not None:
        return _face_analyzer

    # Reuse ModelManager's face_analyzer if it's already loaded (e.g. server is running)
    try:
        from ..core.model_manager import ModelManager
        if ModelManager._instance is not None and ModelManager._instance.face_analyzer is not None:
            _face_analyzer = ModelManager._instance.face_analyzer
            return _face_analyzer
    except Exception:
        pass

    # Create a lightweight standalone analyzer — detection only, no swap models
    from insightface.app import FaceAnalysis
    logger.info("Loading lightweight face analyzer for upscaler (detection only)...")
    analyzer = FaceAnalysis(
        name='buffalo_l',
        providers=['CPUExecutionProvider'],
        allowed_modules=['detection', 'landmark_2d_106'],
    )
    analyzer.prepare(ctx_id=-1, det_size=(640, 640))
    _face_analyzer = analyzer
    return _face_analyzer


def _detect_face_bbox(image: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Detect the largest face and return padded bounding box (x1, y1, x2, y2)."""
    try:
        analyzer = _get_face_analyzer()
        faces = analyzer.get(image)
    except Exception:
        faces = []

    if not faces:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        rects = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
        if len(rects) == 0:
            return None
        x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
        faces_bbox = [(x, y, x + w, y + h)]
    else:
        faces_bbox = []
        for f in faces:
            bbox = f.bbox.astype(int)
            faces_bbox.append((bbox[0], bbox[1], bbox[2], bbox[3]))

    x1, y1, x2, y2 = max(faces_bbox, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    h_img, w_img = image.shape[:2]
    fw = x2 - x1
    fh = y2 - y1
    pad_x = int(fw * FACE_PAD_RATIO)
    pad_y = int(fh * FACE_PAD_RATIO)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w_img, x2 + pad_x)
    y2 = min(h_img, y2 + pad_y)

    return (x1, y1, x2, y2)


def _create_elliptical_feather_mask(h: int, w: int, feather_ratio: float = 0.15) -> np.ndarray:
    """Create an elliptical soft mask for blending."""
    mask = np.zeros((h, w), dtype=np.float32)
    center = (w // 2, h // 2)
    axes = (int(w * 0.45), int(h * 0.45))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

    blur_size = max(3, int(min(h, w) * feather_ratio))
    if blur_size % 2 == 0:
        blur_size += 1
    mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    return mask


def upscale_face_only(
    image: np.ndarray,
    model_name: str,
    loaded_model: Optional[Any] = None,
) -> Optional[np.ndarray]:
    """
    Mode A: Face-only upscale + blend back.

    1. Detect face, expand bbox with padding
    2. Crop face region
    3. Resize crop to standardized FACE_INPUT_SIZE (128×128)
    4. Upscale with model (e.g. 4x → 512×512)
    5. Resize upscaled result back to original crop dimensions
    6. Create elliptical feathered mask
    7. Alpha blend enhanced face back into original
    """
    t_mode_a = time.time()
    info = UPSCALER_MODELS.get(model_name)
    if not info:
        logger.error(f"Unknown model: {model_name}")
        return None

    logger.info(f"[MODE A] Starting face-only upscale with {info.display_name}")

    t0 = time.time()
    bbox = _detect_face_bbox(image)
    detect_time = time.time() - t0
    if bbox is None:
        logger.info(f"[MODE A step 1] Face detection — no face found — {detect_time:.3f}s")
        logger.warning("No face detected for face-only upscale")
        return None

    x1, y1, x2, y2 = bbox
    logger.info(f"[MODE A step 1] Face detection — bbox ({x1},{y1})-({x2},{y2}) = {x2-x1}x{y2-y1} — {detect_time:.3f}s")
    face_crop = image[y1:y2, x1:x2].copy()
    crop_h, crop_w = face_crop.shape[:2]
    logger.info(f"[MODE A step 2] Crop size: {crop_w}x{crop_h}")

    if crop_h < 10 or crop_w < 10:
        return None

    owns_model = loaded_model is None
    try:
        if loaded_model is None:
            model_path = download_model(info)
            loaded_model = _load_model_for_info(info, model_path)

        t0 = time.time()
        face_input = cv2.resize(face_crop, (info.input_size, info.input_size), interpolation=cv2.INTER_LANCZOS4)
        logger.info(f"[MODE A step 3] Resize {crop_w}x{crop_h} → {info.input_size}x{info.input_size} — {time.time() - t0:.3f}s")

        t0 = time.time()
        upscaled = _run_model(info, loaded_model, face_input)
        up_h, up_w = upscaled.shape[:2]
        logger.info(f"[MODE A step 4] Model inference → {up_w}x{up_h} — {time.time() - t0:.3f}s")

        t0 = time.time()
        enhanced = cv2.resize(upscaled, (crop_w, crop_h), interpolation=cv2.INTER_LANCZOS4)
        logger.info(f"[MODE A step 5] Resize {up_w}x{up_h} → {crop_w}x{crop_h} — {time.time() - t0:.3f}s")

        t0 = time.time()
        mask = _create_elliptical_feather_mask(crop_h, crop_w)
        mask_3ch = np.expand_dims(mask, axis=-1)
        logger.info(f"[MODE A step 6] Create feathered mask — {time.time() - t0:.3f}s")

        t0 = time.time()
        result = image.copy().astype(np.float32)
        region = result[y1:y2, x1:x2]
        blended = region * (1 - mask_3ch) + enhanced.astype(np.float32) * mask_3ch
        result[y1:y2, x1:x2] = blended
        result = result.clip(0, 255).astype(np.uint8)
        logger.info(f"[MODE A step 7] Alpha blend — {time.time() - t0:.3f}s")

        logger.info(f"[MODE A total] Face-only upscale done — {time.time() - t_mode_a:.3f}s")
        return result

    except Exception as e:
        logger.error(f"Face-only upscale failed with {model_name}: {e}")
        return None
    finally:
        if owns_model and loaded_model is not None:
            _cleanup_model(loaded_model)


def upscale_full_image(
    image: np.ndarray,
    model_name: str,
    loaded_model: Optional[Any] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """
    Mode B: Full image upscale + face boundary smoothing.

    1. Upscale entire image
    2. Detect face in upscaled result
    3. Apply Gaussian smoothing at face boundary edges
    4. Return (full_res_output, downscaled_to_original_size)
    """
    t_mode_b = time.time()
    info = UPSCALER_MODELS.get(model_name)
    if not info:
        logger.error(f"Unknown model: {model_name}")
        return None

    orig_h, orig_w = image.shape[:2]
    logger.info(f"[MODE B] Starting full-image upscale with {info.display_name} on {orig_w}x{orig_h}")

    owns_model = loaded_model is None
    try:
        if loaded_model is None:
            model_path = download_model(info)
            loaded_model = _load_model_for_info(info, model_path)

        t0 = time.time()
        upscaled = _run_model(info, loaded_model, image)
        up_h, up_w = upscaled.shape[:2]
        logger.info(f"[MODE B step 1] Model inference {orig_w}x{orig_h} → {up_w}x{up_h} — {time.time() - t0:.3f}s")

        t0 = time.time()
        bbox = _detect_face_bbox(upscaled)
        detect_time = time.time() - t0

        if bbox is not None:
            t0 = time.time()
            x1, y1, x2, y2 = bbox
            logger.info(f"[MODE B step 2] Face detection — bbox ({x1},{y1})-({x2},{y2}) — {detect_time:.3f}s")
            up_h, up_w = upscaled.shape[:2]
            fw = x2 - x1
            fh = y2 - y1

            boundary_mask = np.zeros((up_h, up_w), dtype=np.float32)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = (fw // 2, fh // 2)
            cv2.ellipse(boundary_mask, center, axes, 0, 0, 360, 1.0, -1)

            blur_size = max(3, int(min(fw, fh) * 0.08))
            if blur_size % 2 == 0:
                blur_size += 1
            boundary_mask = cv2.GaussianBlur(boundary_mask, (blur_size, blur_size), 0)

            smooth_size = max(3, int(min(fw, fh) * 0.04))
            if smooth_size % 2 == 0:
                smooth_size += 1
            smoothed = cv2.GaussianBlur(upscaled, (smooth_size, smooth_size), 0)

            edge_mask = cv2.GaussianBlur(boundary_mask, (blur_size, blur_size), 0)
            inner_mask = np.zeros_like(boundary_mask)
            inner_axes = (int(fw * 0.4), int(fh * 0.4))
            cv2.ellipse(inner_mask, center, inner_axes, 0, 0, 360, 1.0, -1)
            inner_mask = cv2.GaussianBlur(inner_mask, (blur_size, blur_size), 0)

            ring_mask = np.clip(edge_mask - inner_mask, 0, 1)
            ring_3ch = np.expand_dims(ring_mask, axis=-1)

            upscaled = (upscaled.astype(np.float32) * (1 - ring_3ch * 0.3) +
                        smoothed.astype(np.float32) * (ring_3ch * 0.3))
            upscaled = upscaled.clip(0, 255).astype(np.uint8)
            logger.info(f"[MODE B step 3] Boundary smoothing — {time.time() - t0:.3f}s")
        else:
            logger.info(f"[MODE B step 3] No face found — skipping boundary smoothing")

        t0 = time.time()
        downscaled = cv2.resize(upscaled, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        logger.info(f"[MODE B step 4] Downscale {up_w}x{up_h} → {orig_w}x{orig_h} — {time.time() - t0:.3f}s")

        logger.info(f"[MODE B total] Full-image upscale done — {time.time() - t_mode_b:.3f}s")
        return upscaled, downscaled

    except Exception as e:
        logger.error(f"Full image upscale failed with {model_name}: {e}")
        return None
    finally:
        if owns_model and loaded_model is not None:
            _cleanup_model(loaded_model)


def run_upscale_experiment(
    image: np.ndarray,
    session_id: str,
    model_names: Optional[list[str]] = None,
    mode: str = "both",
) -> dict:
    """
    Run the full upscale experiment matrix.

    Args:
        image: BGR input image (already face-swapped)
        session_id: Unique session ID for saving results
        model_names: List of model names to test (default: all)

    Returns:
        Dict with results for each model and mode, including file paths and timings.
    """
    t_experiment = time.time()
    _ensure_dirs()
    session_dir = UPSCALE_RESULTS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    if model_names is None:
        model_names = DEFAULT_MODEL_ORDER

    logger.info(f"[EXPERIMENT] Starting upscale experiment — image: {image.shape[1]}x{image.shape[0]}, models: {len(model_names)}, mode: {mode}")

    original_path = session_dir / "original.png"
    cv2.imwrite(str(original_path), image)

    face_region_file = None
    bbox = _detect_face_bbox(image)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        annotated = image.copy()
        overlay = annotated.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 100), -1)
        cv2.addWeighted(overlay, 0.2, annotated, 0.8, 0, annotated)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 100), 3)
        face_region_file = "original_face_region.png"
        cv2.imwrite(str(session_dir / face_region_file), annotated)

    results = {
        "session_id": session_id,
        "original": "original.png",
        "face_region": face_region_file,
        "original_size": {"width": image.shape[1], "height": image.shape[0]},
        "mode": mode,
        "models": {},
    }

    for model_name in model_names:
        info = UPSCALER_MODELS.get(model_name)
        if not info:
            continue

        model_result = {
            "display_name": info.display_name,
            "scale": info.scale,
            "architecture": info.architecture,
            "category": info.category,
            "description": info.description,
            "mode_a": None,
            "mode_b": None,
        }

        loaded_model = None
        t_model_total = time.time()
        try:
            t0 = time.time()
            model_path = download_model(info)
            dl_time = time.time() - t0
            if dl_time > 0.1:
                logger.info(f"[EXPERIMENT] Downloaded {info.display_name} — {dl_time:.3f}s")
            else:
                logger.info(f"[EXPERIMENT] {info.display_name} already downloaded")

            t0 = time.time()
            loaded_model = _load_model_for_info(info, model_path)
            logger.info(f"[EXPERIMENT] Loaded {info.display_name} — {time.time() - t0:.3f}s")

            if mode in ("face_only", "both"):
                logger.info(f"Running {info.display_name} — Mode A (face only)...")
                t0 = time.time()
                try:
                    face_result = upscale_face_only(image, model_name, loaded_model=loaded_model)
                    elapsed_a = time.time() - t0

                    if face_result is not None:
                        fname_a = f"{model_name}_face_only.png"
                        cv2.imwrite(str(session_dir / fname_a), face_result)
                        model_result["mode_a"] = {
                            "filename": fname_a,
                            "time_seconds": round(elapsed_a, 2),
                            "size": {"width": face_result.shape[1], "height": face_result.shape[0]},
                        }
                    else:
                        model_result["mode_a"] = {"error": "Face detection failed", "time_seconds": round(elapsed_a, 2)}
                except Exception as e:
                    model_result["mode_a"] = {"error": str(e), "time_seconds": round(time.time() - t0, 2)}

            if mode in ("full_image", "both"):
                logger.info(f"Running {info.display_name} — Mode B (full image)...")
                t0 = time.time()
                try:
                    full_result = upscale_full_image(image, model_name, loaded_model=loaded_model)
                    elapsed_b = time.time() - t0

                    if full_result is not None:
                        full_res, downscaled = full_result

                        fname_b = f"{model_name}_full_image.png"
                        cv2.imwrite(str(session_dir / fname_b), downscaled)

                        fname_b_full = f"{model_name}_full_image_hires.png"
                        cv2.imwrite(str(session_dir / fname_b_full), full_res)

                        model_result["mode_b"] = {
                            "filename": fname_b,
                            "filename_hires": fname_b_full,
                            "time_seconds": round(elapsed_b, 2),
                            "size": {"width": downscaled.shape[1], "height": downscaled.shape[0]},
                            "hires_size": {"width": full_res.shape[1], "height": full_res.shape[0]},
                        }
                    else:
                        model_result["mode_b"] = {"error": "Upscale failed", "time_seconds": round(elapsed_b, 2)}
                except Exception as e:
                    model_result["mode_b"] = {"error": str(e), "time_seconds": round(time.time() - t0, 2)}

        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            model_result["mode_a"] = {"error": f"Model load failed: {e}", "time_seconds": 0}
            model_result["mode_b"] = {"error": f"Model load failed: {e}", "time_seconds": 0}
        finally:
            if loaded_model is not None:
                _cleanup_model(loaded_model)
                loaded_model = None

        results["models"][model_name] = model_result
        logger.info(f"[EXPERIMENT] {info.display_name} done — {time.time() - t_model_total:.3f}s total")

    logger.info(f"[EXPERIMENT] All models complete — {time.time() - t_experiment:.3f}s total")
    return results


def get_available_models() -> list[dict]:
    """Return list of available models with their info and download status."""
    _ensure_dirs()
    models = []
    for name in DEFAULT_MODEL_ORDER:
        info = UPSCALER_MODELS[name]
        local_path = UPSCALER_MODELS_DIR / info.filename
        engine_available = True
        if info.engine == "gfpgan" and not GFPGAN_AVAILABLE:
            engine_available = False
        models.append({
            "name": info.name,
            "display_name": info.display_name,
            "scale": info.scale,
            "architecture": info.architecture,
            "category": info.category,
            "description": info.description + (" (⚠ gfpgan not installed)" if not engine_available else ""),
            "downloaded": local_path.exists(),
            "filename": info.filename,
            "engine_available": engine_available,
        })
    return models
