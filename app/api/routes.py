"""
API Routes - Target management with folder-based structure.

Each target has:
- Its own folder under data/targets/
- A default image
- Variations keyed by numeric parameters (all numeric for matrix view)
"""

import base64
import time
import logging
import shutil
import zipfile
import io
import os
from typing import Optional, List
from datetime import datetime
import json
import uuid
import asyncio

from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Query, Body
from fastapi.responses import Response, JSONResponse, StreamingResponse, FileResponse

from .schemas import (
    AnalysisResponse, SwapResponse, PipelineResponse, HealthResponse, StatsResponse,
    GlassesInfo, SkinToneInfo, FacialHairInfo, FaceShapeInfo,
    TargetSchema, TargetDetailSchema, TargetListResponse, VariationSchema,
    TargetCreateRequest, TargetUpdateRequest, MatchResponse,
    BulkAnalysisItem, BulkAnalysisResponse
)
from ..core.unified_pipeline import get_pipeline
from ..core.model_manager import get_model_manager
from ..matching.target_database import get_database, VariationKey, TARGETS_DIR
from ..matching.matcher import get_matcher
from ..swap.faceswap import get_face_swapper
from ..config import SHOW_DEBUG_INFO, SWAP_MODEL
from ..config_manager import get_config_manager

logger = logging.getLogger(__name__)

router = APIRouter()


def _build_variation_key(result, config_mgr) -> VariationKey:
    """Build VariationKey using configurable bucket indices from raw metric values."""
    return VariationKey(
        skin_tone=config_mgr.ita_to_bucket_index(result.skin_tone_result.ita_angle) if result.skin_tone_result else 0,
        glasses=config_mgr.glasses_confidence_to_bucket_index(result.glasses_result.raw_score) if result.glasses_result else 0,
        facial_hair=config_mgr.coverage_to_bucket_index(result.beard_result.coverage_percentage) if result.beard_result else 0,
        face_shape=config_mgr.ratio_to_bucket_index(result.face_shape_result.length_to_width_ratio) if result.face_shape_result else 0,
    )


# ============ Analysis Endpoints ============

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_face(
    image: UploadFile = File(..., description="Face image to analyze")
):
    """Analyze a face image and return all detected attributes."""
    image_bytes = await image.read()

    pipeline = get_pipeline()
    result = pipeline.analyze_from_bytes(image_bytes)

    if not result.face_detected:
        return AnalysisResponse(
            face_detected=False,
            error=result.error_message,
            image_width=result.image_width,
            image_height=result.image_height
        )

    # Map string values to numeric IDs
    fh_map = {"clean": 0, "stubble": 1, "mustache": 2, "goatee": 3, "full": 4}
    fs_map = {"oval": 0, "round": 1, "square": 2, "oblong": 3, "heart": 4}

    response = AnalysisResponse(
        face_detected=True,
        image_width=result.image_width,
        image_height=result.image_height,
        attributes=result.attributes.to_dict() if result.attributes else None,
    )

    if result.glasses_result:
        response.glasses = GlassesInfo(
            detected=result.glasses_result.glasses_detected,
            detected_id=1 if result.glasses_result.glasses_detected else 0,
            confidence=result.glasses_result.confidence
        )

    if result.skin_tone_result:
        response.skin_tone = SkinToneInfo(
            monk_scale=result.skin_tone_result.monk_scale,
            ita_angle=round(result.skin_tone_result.ita_angle, 2),
            category=result.skin_tone_result.ita_category,
            hex_color=result.skin_tone_result.dominant_color_hex
        )

    if result.beard_result:
        style = result.beard_result.style
        response.beard = FacialHairInfo(
            style=style,
            style_id=fh_map.get(style, 0),
            coverage=round(result.beard_result.coverage_percentage, 1),
            detected=result.beard_result.beard_detected
        )

    if result.face_shape_result:
        shape = result.face_shape_result.face_shape
        response.face_shape = FaceShapeInfo(
            shape=shape,
            shape_id=fs_map.get(shape, 0),
            ratio=round(result.face_shape_result.length_to_width_ratio, 2)
        )

    return response


def _create_thumbnail_base64(image_bytes: bytes, max_size: int = 80) -> str:
    """Create a small base64-encoded JPEG thumbnail from image bytes."""
    import cv2
    import numpy as np

    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return ""

    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale < 1:
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buffer.tobytes()).decode('utf-8')


@router.post("/analyze-bulk", response_model=BulkAnalysisResponse)
async def analyze_bulk(
    images: List[UploadFile] = File(..., description="Multiple face images to analyze"),
    target_id: Optional[str] = Form(None, description="Specific target to match within (optional)")
):
    """Analyze multiple face images and find matching targets for each."""
    start_time = time.time()

    pipeline = get_pipeline()
    matcher = get_matcher()
    config_mgr = get_config_manager()

    fh_map = {"clean": 0, "stubble": 1, "mustache": 2, "goatee": 3, "full": 4}
    fs_map = {"oval": 0, "round": 1, "square": 2, "oblong": 3, "heart": 4}

    results = []
    analyzed_count = 0
    failed_count = 0

    for image in images:
        image_bytes = await image.read()
        thumbnail_b64 = _create_thumbnail_base64(image_bytes)

        result = pipeline.analyze_from_bytes(image_bytes)

        if not result.face_detected:
            failed_count += 1
            results.append(BulkAnalysisItem(
                filename=image.filename or "unknown",
                face_detected=False,
                error=result.error_message or "No face detected",
                thumbnail=thumbnail_b64,
            ))
            continue

        analyzed_count += 1

        # Build feature info (same pattern as /analyze)
        glasses_info = None
        if result.glasses_result:
            glasses_info = GlassesInfo(
                detected=result.glasses_result.glasses_detected,
                detected_id=1 if result.glasses_result.glasses_detected else 0,
                confidence=result.glasses_result.confidence
            )

        skin_tone_info = None
        if result.skin_tone_result:
            skin_tone_info = SkinToneInfo(
                category_index=result.skin_tone_result.ita_category_index if hasattr(result.skin_tone_result, 'ita_category_index') else 0,
                monk_scale=result.skin_tone_result.monk_scale,
                ita_angle=round(result.skin_tone_result.ita_angle, 2),
                category=result.skin_tone_result.ita_category,
                hex_color=result.skin_tone_result.dominant_color_hex
            )

        beard_info = None
        if result.beard_result:
            style = result.beard_result.style
            beard_info = FacialHairInfo(
                style=style,
                style_id=fh_map.get(style, 0),
                coverage=round(result.beard_result.coverage_percentage, 1),
                detected=result.beard_result.beard_detected
            )

        face_shape_info = None
        if result.face_shape_result:
            shape = result.face_shape_result.face_shape
            face_shape_info = FaceShapeInfo(
                shape=shape,
                shape_id=fs_map.get(shape, 0),
                ratio=round(result.face_shape_result.length_to_width_ratio, 2)
            )

        # Compute configured bucket labels
        bucket_st = bucket_gl = bucket_fh = bucket_fs = None
        if skin_tone_info:
            idx = config_mgr.ita_to_bucket_index(skin_tone_info.ita_angle)
            bucket_st = config_mgr.get_skin_tone_label(idx)
        if glasses_info and result.glasses_result:
            idx = config_mgr.glasses_confidence_to_bucket_index(result.glasses_result.raw_score)
            bucket_gl = config_mgr.get_glasses_label(idx)
        if beard_info:
            idx = config_mgr.coverage_to_bucket_index(beard_info.coverage)
            bucket_fh = config_mgr.get_facial_hair_label(idx)
        if face_shape_info:
            idx = config_mgr.ratio_to_bucket_index(face_shape_info.ratio)
            bucket_fs = config_mgr.get_face_shape_label(idx)

        # Build variation key for matching
        key = _build_variation_key(result, config_mgr)

        # Find matching target
        if target_id:
            match_result = matcher.find_best_in_target(target_id, key)
        else:
            match_result = matcher.find_best_across_targets(key)

        target_image_path = match_result.path if match_result.target else None

        results.append(BulkAnalysisItem(
            filename=image.filename or "unknown",
            face_detected=True,
            glasses=glasses_info,
            skin_tone=skin_tone_info,
            beard=beard_info,
            face_shape=face_shape_info,
            bucket_skin_tone=bucket_st,
            bucket_glasses=bucket_gl,
            bucket_facial_hair=bucket_fh,
            bucket_face_shape=bucket_fs,
            match_target_id=match_result.target.id if match_result.target else None,
            match_target_name=match_result.target.name if match_result.target else None,
            match_target_path=match_result.path,
            match_is_exact=match_result.is_exact_match,
            match_distance=round(match_result.distance, 3),
            match_confidence=round(match_result.confidence, 3),
            match_type=match_result.match_type,
            thumbnail=thumbnail_b64,
            target_image_path=target_image_path,
        ))

    processing_time = (time.time() - start_time) * 1000

    return BulkAnalysisResponse(
        total=len(images),
        analyzed=analyzed_count,
        failed=failed_count,
        results=results,
        processing_time_ms=round(processing_time, 1)
    )


# ============ Target Management Endpoints ============

@router.get("/targets", response_model=TargetListResponse)
async def list_targets():
    """List all targets."""
    db = get_database()
    targets = db.get_all_targets()

    return TargetListResponse(
        targets=[
            TargetSchema(
                id=t.id,
                name=t.name,
                folder=t.folder,
                default_image=t.default_image,
                default_path=t.default_path,
                variation_count=len(t.variations),
                created_date=t.created_date
            )
            for t in targets
        ],
        total=len(targets)
    )


@router.get("/targets/{target_id}", response_model=TargetDetailSchema)
async def get_target(target_id: str):
    """Get detailed target info including all variations."""
    db = get_database()
    target = db.get_target(target_id)

    if not target:
        raise HTTPException(status_code=404, detail="Target not found")

    return TargetDetailSchema(
        id=target.id,
        name=target.name,
        folder=target.folder,
        default_image=target.default_image,
        default_path=target.default_path,
        variation_count=len(target.variations),
        created_date=target.created_date,
        variations=target.get_variations_list()
    )


@router.post("/targets")
async def create_target(
    name: str = Form(..., description="Target name"),
    image: UploadFile = File(..., description="Default image")
):
    """Create a new target with its folder and default image."""
    if not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    db = get_database()

    # Auto-generate folder name from target name
    # Convert to lowercase, replace spaces with underscores, remove special chars
    import re
    folder = re.sub(r'[^a-z0-9_]', '', name.lower().replace(' ', '_'))
    if not folder:
        folder = f"target_{datetime.now().strftime('%Y%m%d%H%M%S')}"

    # If folder exists, append a number
    base_folder = folder
    counter = 1
    while (TARGETS_DIR / folder).exists():
        folder = f"{base_folder}_{counter}"
        counter += 1

    # Create folder
    folder_path = TARGETS_DIR / folder
    folder_path.mkdir(parents=True, exist_ok=True)

    # Save default image
    ext = image.filename.split('.')[-1] if '.' in image.filename else 'png'
    filename = f"default.{ext}"
    file_path = folder_path / filename

    with open(file_path, 'wb') as f:
        shutil.copyfileobj(image.file, f)

    # Create target
    target = db.add_target(name=name, folder=folder, default_image=filename)

    return {
        "status": "created",
        "id": target.id,
        "name": target.name,
        "folder": target.folder
    }


@router.put("/targets/{target_id}")
async def update_target(
    target_id: str,
    name: str = Form(None, description="New name"),
    image: UploadFile = File(None, description="New default image")
):
    """Update a target's name or default image."""
    db = get_database()
    target = db.get_target(target_id)

    if not target:
        raise HTTPException(status_code=404, detail="Target not found")

    new_default = None

    if image and image.filename:
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")

        ext = image.filename.split('.')[-1] if '.' in image.filename else 'png'
        filename = f"default.{ext}"
        file_path = target.folder_path / filename

        with open(file_path, 'wb') as f:
            shutil.copyfileobj(image.file, f)

        new_default = filename

    updated = db.update_target(target_id, name=name, default_image=new_default)

    return {
        "status": "updated",
        "id": updated.id,
        "name": updated.name
    }


@router.delete("/targets/{target_id}")
async def delete_target(
    target_id: str,
    delete_folder: bool = Query(False, description="Also delete the folder and all images")
):
    """Delete a target."""
    db = get_database()

    if not db.delete_target(target_id, delete_folder=delete_folder):
        raise HTTPException(status_code=404, detail="Target not found")

    return {"status": "deleted", "id": target_id}


# ============ Variation Management Endpoints ============

@router.post("/targets/{target_id}/variations")
async def add_variation(
    target_id: str,
    image: UploadFile = File(..., description="Variation image"),
    skin_tone: int = Form(..., ge=0, description="ITA category index (0-based)"),
    glasses: int = Form(0, ge=0, le=1, description="0=no, 1=yes"),
    facial_hair: int = Form(0, ge=0, description="Facial hair index (0-based)"),
    face_shape: int = Form(0, ge=0, description="Face shape index (0-based)")
):
    """Add a variation image to a target for specific parameters."""
    db = get_database()
    target = db.get_target(target_id)

    if not target:
        raise HTTPException(status_code=404, detail="Target not found")

    if not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Create variation key
    key = VariationKey(
        skin_tone=skin_tone,
        glasses=glasses,
        facial_hair=facial_hair,
        face_shape=face_shape
    )

    # Generate filename
    ext = image.filename.split('.')[-1] if '.' in image.filename else 'png'
    filename = f"var_{key.to_key_string()}.{ext}"

    # Read image data
    image_data = await image.read()

    # Add variation (saves image to target folder)
    variation = db.add_variation(
        target_id=target_id,
        filename=filename,
        key=key,
        image_data=image_data
    )

    if not variation:
        raise HTTPException(status_code=500, detail="Failed to add variation")

    return {
        "status": "created",
        "id": variation.id,
        "key": key.to_key_string(),
        "filename": variation.filename,
        "path": f"{target.folder}/{filename}"
    }


@router.delete("/targets/{target_id}/variations")
async def delete_variation(
    target_id: str,
    skin_tone: int = Query(..., ge=0, description="ITA category index (0-based)"),
    glasses: int = Query(0, ge=0, le=1),
    facial_hair: int = Query(0, ge=0, description="Facial hair index (0-based)"),
    face_shape: int = Query(0, ge=0, description="Face shape index (0-based)"),
    delete_file: bool = Query(False, description="Also delete the image file")
):
    """Remove a specific variation from a target by its parameter combination."""
    db = get_database()

    key = VariationKey(
        skin_tone=skin_tone,
        glasses=glasses,
        facial_hair=facial_hair,
        face_shape=face_shape
    )

    if not db.remove_variation(target_id, key, delete_file=delete_file):
        raise HTTPException(status_code=404, detail="Variation not found")

    return {"status": "deleted", "key": key.to_key_string()}


# ============ Matching Endpoints ============

@router.post("/match", response_model=MatchResponse)
async def find_matching_target(
    image: UploadFile = File(..., description="User face image"),
    target_id: Optional[str] = Form(None, description="Specific target to match within")
):
    """
    Analyze user face and find the best matching variation.

    If target_id provided, finds best variation within that target.
    Otherwise, searches across all targets.
    """
    image_bytes = await image.read()
    pipeline = get_pipeline()
    result = pipeline.analyze_from_bytes(image_bytes)

    if not result.face_detected:
        raise HTTPException(
            status_code=400,
            detail=result.error_message or "No face detected"
        )

    config_mgr = get_config_manager()
    key = _build_variation_key(result, config_mgr)

    db = get_database()

    if target_id:
        target = db.get_target(target_id)
        if not target:
            raise HTTPException(status_code=404, detail="Target not found")

        filename, path, is_exact = target.get_best_match(key)

        return MatchResponse(
            target_id=target_id,
            target_name=target.name,
            filename=filename,
            path=path,
            is_exact_match=is_exact,
            user_attributes=key.to_dict()
        )
    else:
        # Search across all targets for exact match first
        targets = db.get_all_targets()

        for target in targets:
            variation = target.get_variation(key)
            if variation:
                return MatchResponse(
                    target_id=target.id,
                    target_name=target.name,
                    filename=variation.filename,
                    path=f"{target.folder}/{variation.filename}",
                    is_exact_match=True,
                    user_attributes=key.to_dict()
                )

        # No exact match, return first target's default
        if targets:
            target = targets[0]
            return MatchResponse(
                target_id=target.id,
                target_name=target.name,
                filename=target.default_image,
                path=target.default_path,
                is_exact_match=False,
                user_attributes=key.to_dict()
            )

        raise HTTPException(status_code=404, detail="No targets found")


# ============ Face Swap Endpoints ============

@router.post("/swap")
async def swap_face(
    source: UploadFile = File(..., description="User face image"),
    target_id: Optional[str] = Form(None, description="Target ID"),
    auto_match: bool = Form(True, description="Auto-select best variation"),
    swap_model: Optional[str] = Form(None, description="Swap model: 'hyperswap' or 'inswapper'")
):
    """
    Perform face swap.

    If target_id provided, uses best match within that target.
    If auto_match=True (default), analyzes face and finds best match.
    """
    source_bytes = await source.read()
    db = get_database()
    config_mgr = get_config_manager()

    target_path = None

    if target_id:
        target = db.get_target(target_id)
        if not target:
            raise HTTPException(status_code=404, detail="Target not found")

        if auto_match:
            pipeline = get_pipeline()
            result = pipeline.analyze_from_bytes(source_bytes)

            if result.face_detected:
                key = _build_variation_key(result, config_mgr)
                filename, path, _ = target.get_best_match(key)
            else:
                filename = target.default_image
                path = target.default_path
        else:
            filename = target.default_image
            path = target.default_path

        target_path = target.folder_path / filename

    elif auto_match:
        pipeline = get_pipeline()
        result = pipeline.analyze_from_bytes(source_bytes)

        if not result.face_detected:
            raise HTTPException(status_code=400, detail="No face detected")

        key = _build_variation_key(result, config_mgr)

        # Find match across all targets
        targets = db.get_all_targets()
        for t in targets:
            variation = t.get_variation(key)
            if variation:
                target_path = t.folder_path / variation.filename
                break

        if not target_path and targets:
            t = targets[0]
            target_path = t.folder_path / t.default_image
    else:
        raise HTTPException(
            status_code=400,
            detail="Either target_id or auto_match=True is required"
        )

    if not target_path or not target_path.exists():
        raise HTTPException(status_code=404, detail="Target image not found")

    with open(target_path, 'rb') as f:
        target_bytes = f.read()

    swapper = get_face_swapper()
    swap_result = swapper.swap_from_bytes(source_bytes, target_bytes, swap_model=swap_model)

    if not swap_result.success:
        raise HTTPException(
            status_code=400,
            detail=swap_result.error_message or "Face swap failed"
        )

    return Response(
        content=swap_result.result_bytes,
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=result.png"}
    )


@router.post("/swap/custom")
async def swap_face_custom(
    source: UploadFile = File(..., description="User face image"),
    target: UploadFile = File(..., description="Custom target image"),
    swap_model: Optional[str] = Form(None, description="Swap model: 'hyperswap' or 'inswapper'")
):
    """Perform face swap with a custom target image."""
    source_bytes = await source.read()
    target_bytes = await target.read()

    swapper = get_face_swapper()
    swap_result = swapper.swap_from_bytes(source_bytes, target_bytes, swap_model=swap_model)

    if not swap_result.success:
        raise HTTPException(
            status_code=400,
            detail=swap_result.error_message or "Face swap failed"
        )

    return Response(
        content=swap_result.result_bytes,
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=result.png"}
    )


# ============ Full Pipeline Endpoint ============

@router.post("/process", response_model=PipelineResponse)
async def full_pipeline(
    image: UploadFile = File(..., description="User face image"),
    target_id: Optional[str] = Query(None, description="Specific target to use"),
    return_analysis: bool = Query(True, description="Include analysis results"),
    swap_model: Optional[str] = Query(None, description="Swap model: 'hyperswap' or 'inswapper'"),
):
    """Complete pipeline: analyze -> match -> swap -> return."""
    start_time = time.time()

    try:
        source_bytes = await image.read()
        db = get_database()

        # Step 1: Analyze
        pipeline = get_pipeline()
        analysis_result = pipeline.analyze_from_bytes(source_bytes)

        if not analysis_result.face_detected:
            return PipelineResponse(
                success=False,
                error=analysis_result.error_message or "No face detected",
                processing_time_ms=(time.time() - start_time) * 1000
            )

        # Map to numeric key
        config_mgr = get_config_manager()
        fh_map = {"clean": 0, "stubble": 1, "mustache": 2, "goatee": 3, "full": 4}
        fs_map = {"oval": 0, "round": 1, "square": 2, "oblong": 3, "heart": 4}

        key = _build_variation_key(analysis_result, config_mgr)

        # Step 2: Find match
        target_path = None
        match_target = None

        if target_id:
            target = db.get_target(target_id)
            if not target:
                return PipelineResponse(
                    success=False,
                    error="Target not found",
                    processing_time_ms=(time.time() - start_time) * 1000
                )
            filename, path, is_exact = target.get_best_match(key)
            target_path = target.folder_path / filename
            match_target = target
        else:
            targets = db.get_all_targets()
            for t in targets:
                variation = t.get_variation(key)
                if variation:
                    target_path = t.folder_path / variation.filename
                    match_target = t
                    break

            if not target_path and targets:
                t = targets[0]
                target_path = t.folder_path / t.default_image
                match_target = t

        if not target_path or not target_path.exists():
            return PipelineResponse(
                success=False,
                error="Target image not found",
                processing_time_ms=(time.time() - start_time) * 1000
            )

        # Step 3: Swap
        with open(target_path, 'rb') as f:
            target_bytes = f.read()

        swapper = get_face_swapper()
        swap_result = swapper.swap_from_bytes(source_bytes, target_bytes, swap_model=swap_model)

        if not swap_result.success:
            return PipelineResponse(
                success=False,
                error=swap_result.error_message or "Face swap failed",
                processing_time_ms=(time.time() - start_time) * 1000
            )

        # Build response
        response = PipelineResponse(
            success=True,
            result_image=base64.b64encode(swap_result.result_bytes).decode('utf-8'),
            processing_time_ms=(time.time() - start_time) * 1000,
            match_info=MatchResponse(
                target_id=match_target.id if match_target else "",
                target_name=match_target.name if match_target else "",
                filename=target_path.name,
                path=str(target_path.relative_to(TARGETS_DIR)),
                is_exact_match=True,
                user_attributes=key.to_dict()
            ) if match_target else None
        )

        if return_analysis:
            fh_style = analysis_result.beard_result.style if analysis_result.beard_result else "clean"
            fs_shape = analysis_result.face_shape_result.face_shape if analysis_result.face_shape_result else "oval"

            response.analysis = AnalysisResponse(
                face_detected=True,
                image_width=analysis_result.image_width,
                image_height=analysis_result.image_height,
                attributes=analysis_result.attributes.to_dict(),
                glasses=GlassesInfo(
                    detected=analysis_result.glasses_result.glasses_detected,
                    detected_id=1 if analysis_result.glasses_result.glasses_detected else 0,
                    confidence=analysis_result.glasses_result.confidence
                ) if analysis_result.glasses_result else None,
                skin_tone=SkinToneInfo(
                    monk_scale=analysis_result.skin_tone_result.monk_scale,
                    ita_angle=analysis_result.skin_tone_result.ita_angle,
                    category=analysis_result.skin_tone_result.ita_category,
                    hex_color=analysis_result.skin_tone_result.dominant_color_hex
                ) if analysis_result.skin_tone_result else None,
                beard=FacialHairInfo(
                    style=fh_style,
                    style_id=fh_map.get(fh_style, 0),
                    coverage=analysis_result.beard_result.coverage_percentage if analysis_result.beard_result else 0,
                    detected=analysis_result.beard_result.beard_detected if analysis_result.beard_result else False
                ) if analysis_result.beard_result else None,
                face_shape=FaceShapeInfo(
                    shape=fs_shape,
                    shape_id=fs_map.get(fs_shape, 0),
                    ratio=analysis_result.face_shape_result.length_to_width_ratio if analysis_result.face_shape_result else 1.0
                ) if analysis_result.face_shape_result else None,
            )

        return response

    except Exception as e:
        logger.exception("Pipeline error")
        return PipelineResponse(
            success=False,
            error=str(e),
            processing_time_ms=(time.time() - start_time) * 1000
        )


# ============ Health/Status Endpoints ============

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check with model status."""
    manager = get_model_manager()
    db = get_database()

    total_variations = sum(len(t.variations) for t in db.targets.values())

    return HealthResponse(
        status="healthy",
        models_loaded=manager.is_loaded,
        gpu_available=manager.gpu_available,
        targets_count=total_variations
    )


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get database statistics."""
    db = get_database()
    stats = db.get_stats()

    return StatsResponse(
        total_targets=stats["total_targets"],
        total_variations=stats["total_variations"],
        by_skin_tone=stats["by_skin_tone"],
        targets=stats["targets"]
    )


@router.get("/config")
async def get_config():
    """Get public configuration settings."""
    return {
        "show_debug_info": SHOW_DEBUG_INFO
    }


@router.get("/config/swap-model")
async def get_swap_model_config():
    """Get available swap models and the server default."""
    return {
        "default": SWAP_MODEL,
        "available": ["hyperswap", "inswapper"]
    }


# ============ Attribute Configuration Endpoints ============

@router.get("/config/attributes")
async def get_attribute_config():
    """Get current attribute configuration."""
    from ..config_manager import get_config_manager
    manager = get_config_manager()
    return manager.get_config_dict()


@router.put("/config/attributes")
async def update_attribute_config(config: dict = Body(...)):
    """
    Update attribute configuration.

    Expects v2.0 format with bucket-based thresholds:
    {
        "version": "2.0",
        "attributes": {
            "skin_tone": {
                "metric": "ita_angle",
                "metric_range": [-90, 60],
                "unit": "degrees",
                "buckets": [
                    {"label": "Very Light", "min": 55, "max": 60, "color": "#f6ede4"},
                    ...
                ]
            },
            ...
        }
    }
    """
    from ..config_manager import get_config_manager
    manager = get_config_manager()

    try:
        updated = manager.update_config(config)
        return updated.to_dict()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/config/attributes/reset")
async def reset_attribute_config():
    """Reset attribute configuration to defaults."""
    from ..config_manager import get_config_manager
    manager = get_config_manager()
    config = manager.reset_to_defaults()
    return {"status": "reset", "config": config.to_dict()}


@router.get("/export")
async def export_data():
    """
    Export all data as a zip file for backup/restore.
    Includes targets folder and database.json.
    """
    from ..config import DATA_DIR

    # Create zip in memory
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Walk through the data/targets directory
        targets_dir = DATA_DIR / "targets"
        if targets_dir.exists():
            for root, dirs, files in os.walk(targets_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    # Calculate the archive name (relative path from DATA_DIR)
                    arcname = os.path.relpath(file_path, DATA_DIR)
                    zf.write(file_path, arcname)

    zip_buffer.seek(0)

    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"faceswap_backup_{timestamp}.zip"

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )


# ============ Upscale Endpoints ============

@router.get("/api/upscale/models")
async def list_upscale_models():
    """List available upscaler models and their download status."""
    from ..upscale.upscaler import get_available_models
    return get_available_models()


@router.post("/api/upscale/run")
async def run_upscale_experiment_endpoint(
    image: UploadFile = File(..., description="Face-swapped image to upscale"),
    models: str = Form(..., description="JSON array of model names to run"),
    mode: str = Form("both", description="Upscale mode: 'face_only', 'full_image', or 'both'"),
):
    """
    Run upscale experiment on an image across selected models.

    Runs each model in two modes:
    - Mode A (face_only): Crop face, upscale, downscale back, blend with feathered mask
    - Mode B (full_image): Upscale entire image, smooth face boundary, also save hi-res

    Returns JSON with result filenames, timings, and metadata per model.
    """
    import cv2
    import numpy as np
    from ..upscale.upscaler import run_upscale_experiment

    image_bytes = await image.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    try:
        model_names = json.loads(models)
    except (json.JSONDecodeError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid models JSON")

    if not isinstance(model_names, list) or len(model_names) == 0:
        raise HTTPException(status_code=400, detail="models must be a non-empty JSON array of model name strings")

    if mode not in ("face_only", "full_image", "both"):
        raise HTTPException(status_code=400, detail="mode must be 'face_only', 'full_image', or 'both'")

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]

    results = await asyncio.to_thread(run_upscale_experiment, img, session_id, model_names, mode)

    return JSONResponse(results)


@router.get("/api/upscale/results/{session_id}/{filename}")
async def get_upscale_result(session_id: str, filename: str):
    """Serve a result image from an upscale experiment session."""
    from ..config import UPSCALE_RESULTS_DIR

    file_path = UPSCALE_RESULTS_DIR / session_id / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Result file not found")

    try:
        file_path.resolve().relative_to(UPSCALE_RESULTS_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid path")

    return FileResponse(str(file_path), media_type="image/png")


@router.post("/swap/with-analysis")
async def swap_face_with_analysis(
    source: UploadFile = File(..., description="User face image"),
    target_id: Optional[str] = Form(None, description="Target ID"),
    auto_match: bool = Form(True, description="Auto-select best variation"),
    swap_model: Optional[str] = Form(None, description="Swap model: 'hyperswap' or 'inswapper'")
):
    """
    Perform face swap and return both the result image and analysis data.
    Returns JSON with base64 encoded image and full analysis details.
    """
    source_bytes = await source.read()
    db = get_database()
    config_mgr = get_config_manager()

    analysis_data = None
    match_info = None
    target_path = None
    matched_target = None
    matched_variation_key = None
    is_exact_match = False

    if target_id:
        target = db.get_target(target_id)
        if not target:
            raise HTTPException(status_code=404, detail="Target not found")

        if auto_match:
            pipeline = get_pipeline()
            result = pipeline.analyze_from_bytes(source_bytes)

            if result.face_detected:
                key = _build_variation_key(result, config_mgr)
                filename, path, is_exact_match = target.get_best_match(key)
                matched_variation_key = key

                # Build analysis data (convert numpy types to Python native)
                analysis_data = {
                    "skin_tone": {
                        "monk_scale": int(result.attributes.skin_tone_monk),
                        "ita_angle": round(float(result.skin_tone_result.ita_angle), 2) if result.skin_tone_result else None,
                        "category": config_mgr.get_skin_tone_label(key.skin_tone),
                        "hex_color": str(result.skin_tone_result.dominant_color_hex) if result.skin_tone_result else None
                    },
                    "glasses": {
                        "detected": bool(result.attributes.glasses),
                        "confidence": round(float(result.glasses_result.confidence) * 100, 1) if result.glasses_result else None
                    },
                    "facial_hair": {
                        "style": str(result.attributes.facial_hair_style),
                        "style_id": int(key.facial_hair),
                        "style_name": config_mgr.get_facial_hair_label(key.facial_hair),
                        "coverage": round(float(result.beard_result.coverage_percentage), 1) if result.beard_result else 0,
                        "detected": bool(result.beard_result.beard_detected) if result.beard_result else False
                    },
                    "face_shape": {
                        "shape": str(result.attributes.face_shape),
                        "shape_id": int(key.face_shape),
                        "shape_name": config_mgr.get_face_shape_label(key.face_shape),
                        "ratio": round(float(result.face_shape_result.length_to_width_ratio), 2) if result.face_shape_result else None
                    }
                }
            else:
                filename = target.default_image
                path = target.default_path
        else:
            filename = target.default_image
            path = target.default_path

        target_path = target.folder_path / filename
        matched_target = target

    elif auto_match:
        pipeline = get_pipeline()
        result = pipeline.analyze_from_bytes(source_bytes)

        if not result.face_detected:
            raise HTTPException(status_code=400, detail="No face detected")

        key = _build_variation_key(result, config_mgr)
        matched_variation_key = key

        # Build analysis data (convert numpy types to Python native)
        analysis_data = {
            "skin_tone": {
                "monk_scale": int(result.attributes.skin_tone_monk),
                "ita_angle": round(float(result.skin_tone_result.ita_angle), 2) if result.skin_tone_result else None,
                "category": config_mgr.get_skin_tone_label(key.skin_tone),
                "hex_color": str(result.skin_tone_result.dominant_color_hex) if result.skin_tone_result else None
            },
            "glasses": {
                "detected": bool(result.attributes.glasses),
                "confidence": round(float(result.glasses_result.confidence) * 100, 1) if result.glasses_result else None
            },
            "facial_hair": {
                "style": str(result.attributes.facial_hair_style),
                "style_id": int(key.facial_hair),
                "style_name": config_mgr.get_facial_hair_label(key.facial_hair),
                "coverage": round(float(result.beard_result.coverage_percentage), 1) if result.beard_result else 0,
                "detected": bool(result.beard_result.beard_detected) if result.beard_result else False
            },
            "face_shape": {
                "shape": str(result.attributes.face_shape),
                "shape_id": int(key.face_shape),
                "shape_name": config_mgr.get_face_shape_label(key.face_shape),
                "ratio": round(float(result.face_shape_result.length_to_width_ratio), 2) if result.face_shape_result else None
            }
        }

        # Find match across all targets
        targets = db.get_all_targets()
        for t in targets:
            variation = t.get_variation(key)
            if variation:
                target_path = t.folder_path / variation.filename
                matched_target = t
                is_exact_match = True
                break

        if not target_path and targets:
            t = targets[0]
            target_path = t.folder_path / t.default_image
            matched_target = t
            is_exact_match = False
    else:
        raise HTTPException(
            status_code=400,
            detail="Either target_id or auto_match=True is required"
        )

    if not target_path or not target_path.exists():
        raise HTTPException(status_code=404, detail="Target image not found")

    with open(target_path, 'rb') as f:
        target_bytes = f.read()

    swapper = get_face_swapper()
    swap_result = swapper.swap_from_bytes(source_bytes, target_bytes, swap_model=swap_model)

    if not swap_result.success:
        raise HTTPException(
            status_code=400,
            detail=swap_result.error_message or "Face swap failed"
        )

    # Build match info (ensure all values are JSON serializable)
    if matched_target and matched_variation_key:
        # Build the relative image path for frontend
        image_path = f"{matched_target.folder}/{target_path.name}"

        match_info = {
            "target_id": str(matched_target.id),
            "target_name": str(matched_target.name),
            "target_folder": str(matched_target.folder),
            "image_used": str(target_path.name),
            "image_path": image_path,
            "is_exact_match": bool(is_exact_match),
            "variation_key": {
                "skin_tone": int(matched_variation_key.skin_tone),
                "skin_tone_text": config_mgr.get_skin_tone_label(matched_variation_key.skin_tone),
                "glasses": int(matched_variation_key.glasses),
                "glasses_text": config_mgr.get_glasses_label(matched_variation_key.glasses),
                "facial_hair": int(matched_variation_key.facial_hair),
                "facial_hair_text": config_mgr.get_facial_hair_label(matched_variation_key.facial_hair),
                "face_shape": int(matched_variation_key.face_shape),
                "face_shape_text": config_mgr.get_face_shape_label(matched_variation_key.face_shape)
            }
        }

    return JSONResponse({
        "success": True,
        "result_image": base64.b64encode(swap_result.result_bytes).decode('utf-8'),
        "analysis": analysis_data,
        "match_info": match_info
    })
