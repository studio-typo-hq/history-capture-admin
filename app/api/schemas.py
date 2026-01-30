"""
Pydantic schemas for API request/response models.

All parameters are numeric for the matrix view:
- skin_tone: 1-10
- glasses: 0 or 1
- facial_hair: 0-4 (clean=0, stubble=1, mustache=2, goatee=3, full=4)
- face_shape: 0-4 (oval=0, round=1, square=2, oblong=3, heart=4)
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


# ============ Analysis Schemas ============

class SkinToneInfo(BaseModel):
    monk_scale: int = Field(..., ge=1, le=10, description="Monk Skin Tone Scale (1-10)")
    ita_angle: float = Field(..., description="ITA angle in degrees")
    category: str = Field(..., description="ITA category (Very Light, Light, etc.)")
    hex_color: str = Field(..., description="Dominant skin color as hex")


class FacialHairInfo(BaseModel):
    style: str = Field(..., description="Facial hair style")
    style_id: int = Field(0, ge=0, le=4, description="Numeric ID (0-4)")
    coverage: float = Field(..., description="Coverage percentage")
    detected: bool = Field(..., description="Whether facial hair was detected")


class FaceShapeInfo(BaseModel):
    shape: str = Field(..., description="Face shape classification")
    shape_id: int = Field(0, ge=0, le=4, description="Numeric ID (0-4)")
    ratio: float = Field(..., description="Length-to-width ratio")


class GlassesInfo(BaseModel):
    detected: bool = Field(..., description="Whether glasses were detected")
    detected_id: int = Field(0, ge=0, le=1, description="0 or 1")
    confidence: float = Field(..., description="Detection confidence")


class AnalysisResponse(BaseModel):
    face_detected: bool
    error: Optional[str] = None
    image_width: int = 0
    image_height: int = 0

    # Unified attributes for matching (all numeric)
    attributes: Optional[Dict[str, Any]] = None

    # Individual results
    glasses: Optional[GlassesInfo] = None
    skin_tone: Optional[SkinToneInfo] = None
    beard: Optional[FacialHairInfo] = None
    face_shape: Optional[FaceShapeInfo] = None


# ============ Variation Key Schema (All Numeric) ============

class VariationKeySchema(BaseModel):
    """All numeric parameters for matrix view."""
    skin_tone: int = Field(..., ge=1, le=10, description="Monk scale 1-10")
    glasses: int = Field(0, ge=0, le=1, description="0=no, 1=yes")
    facial_hair: int = Field(0, ge=0, le=4, description="0=clean, 1=stubble, 2=mustache, 3=goatee, 4=full")
    face_shape: int = Field(0, ge=0, le=4, description="0=oval, 1=round, 2=square, 3=oblong, 4=heart")


class VariationSchema(BaseModel):
    """A specific image variation."""
    id: str
    filename: str
    path: str
    skin_tone: int
    glasses: int
    facial_hair: int
    face_shape: int
    facial_hair_label: str = ""
    face_shape_label: str = ""


# ============ Target Schemas ============

class TargetSchema(BaseModel):
    """A target with its folder."""
    id: str
    name: str
    folder: str
    default_image: str
    default_path: str
    variation_count: int = 0
    created_date: str = ""


class TargetDetailSchema(TargetSchema):
    """Full target details with variations."""
    variations: List[VariationSchema] = []


class TargetListResponse(BaseModel):
    """List of all targets."""
    targets: List[TargetSchema]
    total: int


class TargetCreateRequest(BaseModel):
    """Create a new target."""
    name: str
    folder: str
    default_image: str = "default.png"


class TargetUpdateRequest(BaseModel):
    """Update a target."""
    name: Optional[str] = None
    default_image: Optional[str] = None


# ============ Variation Upload ============

class VariationAddRequest(BaseModel):
    """Add a variation to a target."""
    skin_tone: int = Field(..., ge=1, le=10)
    glasses: int = Field(0, ge=0, le=1)
    facial_hair: int = Field(0, ge=0, le=4)
    face_shape: int = Field(0, ge=0, le=4)


# ============ Matching Schemas ============

class MatchResponse(BaseModel):
    """Match result."""
    target_id: str
    target_name: str
    filename: str
    path: str
    is_exact_match: bool
    user_attributes: Dict[str, Any]


# ============ Swap Schemas ============

class SwapResponse(BaseModel):
    success: bool
    error: Optional[str] = None
    source_faces: int = 0
    target_faces: int = 0


# ============ Pipeline Schemas ============

class PipelineResponse(BaseModel):
    success: bool
    error: Optional[str] = None
    analysis: Optional[AnalysisResponse] = None
    match_info: Optional[MatchResponse] = None
    result_image: Optional[str] = None
    processing_time_ms: float = 0


# ============ Health/Status Schemas ============

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    gpu_available: bool
    targets_count: int


class StatsResponse(BaseModel):
    """Database statistics."""
    total_targets: int
    total_variations: int
    by_skin_tone: Dict[str, int]
    targets: List[Dict[str, Any]]
