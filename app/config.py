"""
Unified configuration settings for Face Swap application.
"""
import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
APP_DIR = BASE_DIR / "app"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Target database
TARGETS_DIR = DATA_DIR / "targets"
TARGETS_IMAGES_DIR = TARGETS_DIR / "images"
TARGETS_DB_PATH = TARGETS_DIR / "database.json"

# Test faces
TEST_FACES_DIR = DATA_DIR / "test_faces"

# =============================================================================
# Model Paths
# =============================================================================

# CelebA model for glasses detection
CELEBA_MODEL_DIR = MODELS_DIR / "facial_attributes"
CELEBA_MODEL_PATH = CELEBA_MODEL_DIR / "model_inception_facial_keypoints.h5"
CELEBA_MODEL_INPUT_SIZE = (128, 128)
GDRIVE_MODEL_ID = "1NWz2E3b75mO_Ox8tb9d77vBi8dNHUv1T"

# MediaPipe face landmarker
MEDIAPIPE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# InsightFace models
INSIGHTFACE_MODEL_DIR = MODELS_DIR / "insightface"
INSWAPPER_MODEL_PATH = MODELS_DIR / "inswapper_128.onnx"
HYPERSWAP_MODEL_PATH = MODELS_DIR / "hyperswap_1c_256.onnx"

# Swap model selection: "hyperswap" or "inswapper" (env: SWAP_MODEL)
SWAP_MODEL = os.environ.get("SWAP_MODEL", "inswapper").lower()
if SWAP_MODEL not in ("inswapper", "hyperswap"):
    raise ValueError(f"Invalid SWAP_MODEL: '{SWAP_MODEL}'. Must be 'inswapper' or 'hyperswap'")

# GFPGAN face restoration model
GFPGAN_MODEL_PATH = MODELS_DIR / "GFPGANv1.4.pth"
GFPGAN_MODEL_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
FACE_RESTORE = os.environ.get("FACE_RESTORE", "true").lower() == "true"

# =============================================================================
# Face Detection Settings
# =============================================================================

# MediaPipe settings
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5

# MTCNN fallback settings (for glasses detection)
MTCNN_MIN_FACE_SIZE = (40, 40)
MTCNN_CONFIDENCE_THRESHOLD = 0.9
FACE_PADDING = 0.1  # 10% padding around detected face

# =============================================================================
# Glasses Detection (CelebA)
# =============================================================================

EYEGLASSES_THRESHOLD = 0.55
CELEBA_ATTRIBUTES = {
    "Eyeglasses": 15,
    "No_Beard": 24,
    "Mustache": 22,
    "Goatee": 16,
}

# CelebA facial hair detection indices and threshold
CELEBA_NO_BEARD_INDEX = 24
CELEBA_MUSTACHE_INDEX = 22
CELEBA_GOATEE_INDEX = 16
CELEBA_BEARD_THRESHOLD = 50  # On 0-100 scale (i.e. 0.50 on 0-1 scale)

# =============================================================================
# Skin Tone Settings (Monk Scale)
# =============================================================================

# ITA (Individual Typology Angle) to Monk Scale mapping
ITA_TO_MONK = [
    (55, 1),    # Very Light: ITA > 55 -> Monk 1
    (48, 2),    # Light: 48 < ITA <= 55 -> Monk 2
    (41, 3),    # Light: 41 < ITA <= 48 -> Monk 3
    (34, 4),    # Light-Medium: 34 < ITA <= 41 -> Monk 4
    (28, 5),    # Medium: 28 < ITA <= 34 -> Monk 5
    (19, 6),    # Medium-Tan: 19 < ITA <= 28 -> Monk 6
    (10, 7),    # Tan: 10 < ITA <= 19 -> Monk 7
    (-30, 8),   # Brown: -30 < ITA <= 10 -> Monk 8
    (-55, 9),   # Dark: -55 < ITA <= -30 -> Monk 9
    (float('-inf'), 10),  # Very Dark: ITA <= -55 -> Monk 10
]

ITA_CATEGORIES = {
    "Very Light": (55, float('inf')),
    "Light": (41, 55),
    "Intermediate": (28, 41),
    "Tan": (10, 28),
    "Brown": (-30, 10),
    "Dark": (float('-inf'), -30),
}

# Average human iris diameter for mm calibration
IRIS_DIAMETER_MM = 12.2

# =============================================================================
# Facial Hair Settings
# =============================================================================

# Coverage percentage thresholds for beard style
BEARD_STYLE_THRESHOLDS = {
    "clean": 5,      # < 5%
    "stubble": 15,   # 5-15%
    "short": 30,     # 15-30%
    "medium": 50,    # 30-50%
    "full": 100,     # > 50%
}

BEARD_DETECTION_THRESHOLD = 5  # Minimum coverage % to be considered having a beard

# =============================================================================
# Face Shape Settings
# =============================================================================

# Length-to-width ratio thresholds
FACE_SHAPE_RATIOS = {
    "long": (1.7, float('inf')),
    "oval": (1.45, 1.7),
    "square": (1.35, 1.45),
    "round": (0, 1.35),   # When forehead ≈ jaw
    "heart": (0, 1.35),   # When forehead > jaw
}

# =============================================================================
# Matching Algorithm Settings
# =============================================================================

MATCHING_WEIGHTS = {
    "skin_tone": 0.40,    # Most visually impactful
    "glasses": 0.25,      # Binary, very noticeable
    "facial_hair": 0.20,  # Important for males
    "face_shape": 0.15,   # Least critical for swap
}

# Face shape similarity matrix (lower = more similar)
FACE_SHAPE_SIMILARITY = {
    ("oval", "long"): 0.3,
    ("oval", "heart"): 0.5,
    ("oval", "round"): 0.6,
    ("oval", "square"): 0.8,
    ("long", "heart"): 0.6,
    ("long", "round"): 0.7,
    ("long", "square"): 0.7,
    ("round", "heart"): 0.4,
    ("round", "square"): 0.5,
    ("heart", "square"): 0.6,
}

# =============================================================================
# Upload Settings
# =============================================================================

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB max

# Thumbnail settings
THUMBNAIL_SIZE = (64, 64)

# =============================================================================
# Server Settings
# =============================================================================

DEBUG = os.environ.get("DEBUG", "true").lower() == "true"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

# Show debug/analysis info in UI (set SHOW_DEBUG=true to enable)
SHOW_DEBUG_INFO = os.environ.get("SHOW_DEBUG", "true").lower() == "true"

# =============================================================================
# Facial Hair Style Values (for matching)
# =============================================================================

FACIAL_HAIR_ORDER = {
    "clean": 0,
    "stubble": 1,
    "short": 2,
    "medium": 3,
    "full": 4,
}

FACE_SHAPE_VALUES = ["oval", "long", "round", "heart", "square"]
FACIAL_HAIR_VALUES = ["clean", "stubble", "short", "medium", "full"]
