"""
Pydantic schemas for API request/response models.

All parameters are numeric for the matrix view:
- skin_tone: 0-5 (ITA categories: Very Light=0, Light=1, Intermediate=2, Tan=3, Brown=4, Dark=5)
- glasses: 0 or 1
- facial_hair: 0-N (configurable)
- face_shape: 0-N (configurable)
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


# ============ Attribute Configuration Schemas ============

class AttributeConfigSchema(BaseModel):
    """Configuration for a single attribute."""
    count: int = Field(..., ge=1, description="Number of buckets/categories")
    labels: List[str] = Field(..., description="Labels for each bucket")
    colors: Optional[List[str]] = Field(None, description="Colors for display (skin tone)")
    ita_thresholds: Optional[List[float]] = Field(None, description="ITA angle thresholds (skin tone)")


class FullAttributeConfigSchema(BaseModel):
    """Complete attribute configuration."""
    version: str = "1.0"
    updated: Optional[str] = None
    skin_tone: AttributeConfigSchema
    glasses: AttributeConfigSchema
    facial_hair: AttributeConfigSchema
    face_shape: AttributeConfigSchema


class AttributeConfigResponse(BaseModel):
    """Response wrapper for attribute config."""
    version: str
    updated: Optional[str]
    attributes: Dict[str, AttributeConfigSchema]


# ============ Analysis Schemas ============

class SkinToneInfo(BaseModel):
    category_index: int = Field(..., ge=0, description="ITA category index (0-5)")
    category: str = Field(..., description="ITA category (Very Light, Light, etc.)")
    ita_angle: float = Field(..., description="ITA angle in degrees")
    hex_color: str = Field(..., description="Dominant skin color as hex")
    monk_scale: Optional[int] = Field(None, ge=1, le=10, description="Monk Skin Tone Scale (1-10) - legacy")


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
    skin_tone: int = Field(..., ge=0, description="ITA category index (0-5)")
    glasses: int = Field(0, ge=0, description="0=no, 1=yes (configurable)")
    facial_hair: int = Field(0, ge=0, description="Facial hair index (configurable)")
    face_shape: int = Field(0, ge=0, description="Face shape index (configurable)")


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
    skin_tone: int = Field(..., ge=0, description="ITA category index")
    glasses: int = Field(0, ge=0, description="Glasses index")
    facial_hair: int = Field(0, ge=0, description="Facial hair index")
    face_shape: int = Field(0, ge=0, description="Face shape index")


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


# ============ Bulk Analysis Schemas ============

class BulkAnalysisItem(BaseModel):
    """Result for a single image in bulk analysis."""
    filename: str
    face_detected: bool
    error: Optional[str] = None
    glasses: Optional[GlassesInfo] = None
    skin_tone: Optional[SkinToneInfo] = None
    beard: Optional[FacialHairInfo] = None
    face_shape: Optional[FaceShapeInfo] = None
    # Configured bucket labels (from attribute configurator)
    bucket_skin_tone: Optional[str] = None
    bucket_glasses: Optional[str] = None
    bucket_facial_hair: Optional[str] = None
    bucket_face_shape: Optional[str] = None
    match_target_id: Optional[str] = None
    match_target_name: Optional[str] = None
    match_target_path: Optional[str] = None
    match_is_exact: Optional[bool] = None
    match_distance: Optional[float] = None
    match_confidence: Optional[float] = None
    match_type: Optional[str] = None
    thumbnail: Optional[str] = None
    target_image_path: Optional[str] = None


class BulkAnalysisResponse(BaseModel):
    """Response for bulk analysis."""
    total: int
    analyzed: int
    failed: int
    results: List[BulkAnalysisItem]
    processing_time_ms: float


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
