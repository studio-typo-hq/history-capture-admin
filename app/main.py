"""
Main FastAPI application - Entry point for the unified face swap system.
"""

import sys
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .api.routes import router
from .api.exhibition_routes import router as exhibition_router
from .config import HOST, PORT, DEBUG
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan events.

    Startup: Pre-load models for faster first request
    Shutdown: Cleanup resources
    """
    logger.info("Starting Face Swap Unified application...")

    # Pre-load the face analysis pipeline (MediaPipe)
    # This downloads the model if needed
    from .core.unified_pipeline import get_pipeline
    try:
        pipeline = get_pipeline()
        logger.info("Face analysis pipeline ready")
    except Exception as e:
        logger.warning(f"Failed to pre-load analysis pipeline: {e}")

    # Load the target database
    from .matching.target_database import get_database
    db = get_database()
    logger.info(f"Target database loaded: {len(db.targets)} targets")

    # Note: InsightFace models are loaded lazily on first swap request
    # to keep startup fast

    yield

    # Shutdown
    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Face Swap Unified",
    description="""
    Unified face analysis and face swap system.

    ## Features
    - Analyze faces for: glasses, skin tone (ITA categories), facial hair, face shape
    - Auto-match to best target image based on attributes
    - Perform face swaps using InsightFace
    - Configurable attribute ranges via /admin/config

    ## Endpoints
    - `POST /analyze` - Analyze a face image
    - `GET /targets` - List available target images
    - `POST /match` - Find best matching target for a face
    - `POST /swap` - Perform face swap
    - `POST /process` - Full pipeline (analyze + match + swap)
    - `GET /config/attributes` - Get attribute configuration
    """,
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)
app.include_router(exhibition_router)

# Static files for web interface
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Serve video files (Loop.mp4, Countdown.mp4)
if hasattr(sys, '_MEIPASS'):
    videos_dir = Path(sys._MEIPASS)
else:
    videos_dir = Path(__file__).parent.parent
if (videos_dir / "Loop.mp4").exists() or (videos_dir / "Countdown.mp4").exists():
    app.mount("/videos", StaticFiles(directory=str(videos_dir)), name="videos")

# Serve target images - mount at /targets so /targets/images/file.png works
targets_dir = Path(__file__).parent.parent / "data" / "targets"
if targets_dir.exists():
    app.mount("/targets", StaticFiles(directory=str(targets_dir)), name="target_images")

# Serve pre-rendered roulette frames (one PNG per highlighted row)
if hasattr(sys, '_MEIPASS'):
    roulette_frames_dir = Path(sys._MEIPASS) / "AMMATIT-RULETTI-PNG"
else:
    roulette_frames_dir = Path(__file__).parent.parent / "AMMATIT-RULETTI-PNG"
if roulette_frames_dir.exists():
    app.mount("/roulette-frames", StaticFiles(directory=str(roulette_frames_dir)), name="roulette_frames")


@app.get("/")
async def root():
    """Serve the main web interface."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {
        "message": "Face Swap Unified API",
        "docs": "/docs",
        "version": "1.0.0"
    }


@app.get("/admin")
async def admin():
    """Serve the admin panel."""
    admin_path = static_dir / "admin.html"
    if admin_path.exists():
        return FileResponse(str(admin_path))
    return {"error": "Admin panel not found"}


@app.get("/admin/config")
async def admin_config():
    """Serve the attribute configuration page."""
    config_path = static_dir / "config.html"
    if config_path.exists():
        return FileResponse(str(config_path))
    return {"error": "Config page not found"}


@app.get("/exhibition")
async def exhibition_page():
    """Serve the exhibition display page."""
    path = static_dir / "exhibition.html"
    if path.exists():
        return FileResponse(str(path))
    return {"error": "Exhibition page not found"}


@app.get("/bulk")
async def bulk_analysis():
    """Serve the bulk analysis page."""
    bulk_path = static_dir / "bulk.html"
    if bulk_path.exists():
        return FileResponse(str(bulk_path))
    return {"error": "Bulk analysis page not found"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        reload=DEBUG
    )
