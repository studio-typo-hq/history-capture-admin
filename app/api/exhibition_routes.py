"""
Exhibition mode – browser-based display.

Runs the same pipeline as exhibition.py but serves via WebSocket to a browser page.
States: idle → countdown → processing → result → idle
"""

import os
import sys
import json
import time
import random
import socket
import base64
import asyncio
import logging
import threading
from pathlib import Path
from enum import Enum
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/exhibition", tags=["exhibition"])

# ── Configuration ───────────────────────────────────────────────────

MEDIA_FOLDER = Path(os.environ.get("EXHIBITION_MEDIA", "C:/Media"))
RESULTS_FOLDER = Path(os.environ.get("EXHIBITION_RESULTS", "./results"))              # all generations (team clears daily)
LATEST_FOLDER = Path(os.environ.get("EXHIBITION_LATEST", "./latest-results"))       # one per target (carousel source)
UDP_PORT = int(os.environ.get("EXHIBITION_UDP_PORT", "123"))
POLL_TIMEOUT_SECS = float(os.environ.get("EXHIBITION_POLL_TIMEOUT", "15"))

# ── Tunable display config (exhibition_config.json) ─────────────────
DEFAULT_CONFIG = {
    "slide_interval_ms": 3000,
    "result_display_ms": 5000,
    "error_display_ms": 4000,
    "roulette": {
        "min_spin_ms": 2000,
        "windown_ms": 2500,
        "hold_ms": 2800,
        "tick_start_ms": 45,
        "tick_end_ms": 750,
        "smoothing": 3.2,
    },
}

_CONFIG_BASE = Path(sys._MEIPASS) if hasattr(sys, "_MEIPASS") else Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = Path(os.environ.get("EXHIBITION_CONFIG", str(_CONFIG_BASE / "exhibition_config.json")))


def _load_display_config() -> dict:
    cfg = {**DEFAULT_CONFIG, "roulette": {**DEFAULT_CONFIG["roulette"]}}
    try:
        if CONFIG_PATH.exists():
            with open(CONFIG_PATH, "r") as f:
                user_cfg = json.load(f)
            for k, v in user_cfg.items():
                if k.startswith("_"):
                    continue  # comment keys
                if k == "roulette" and isinstance(v, dict):
                    cfg["roulette"].update({rk: rv for rk, rv in v.items() if not rk.startswith("_")})
                else:
                    cfg[k] = v
            logger.info(f"Exhibition: loaded display config from {CONFIG_PATH}")
        else:
            logger.info(f"Exhibition: config not found at {CONFIG_PATH}, using defaults")
    except Exception as e:
        logger.warning(f"Exhibition: failed to load {CONFIG_PATH} ({e}), using defaults")
    return cfg


DISPLAY_CONFIG = _load_display_config()
RESULT_DISPLAY_SECS = DISPLAY_CONFIG["result_display_ms"] / 1000.0
ERROR_DISPLAY_SECS = DISPLAY_CONFIG["error_display_ms"] / 1000.0
ROULETTE_TOTAL_SECS = (
    DISPLAY_CONFIG["roulette"]["min_spin_ms"]
    + DISPLAY_CONFIG["roulette"]["windown_ms"]
    + DISPLAY_CONFIG["roulette"]["hold_ms"]
) / 1000.0

MEDIA_FOLDER.mkdir(parents=True, exist_ok=True)

# Error image shown when capture has no detectable face
_ERROR_IMAGE_BASE = Path(sys._MEIPASS) if hasattr(sys, "_MEIPASS") else Path(__file__).resolve().parent.parent.parent
ERROR_IMAGE_PATH = _ERROR_IMAGE_BASE / "Error.jpg"
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
LATEST_FOLDER.mkdir(parents=True, exist_ok=True)


class State(str, Enum):
    IDLE = "idle"
    COUNTDOWN = "countdown"
    PROCESSING = "processing"
    RESULT = "result"


class ExhibitionState:
    """Singleton state machine for the exhibition."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self.state = State.IDLE
        self.result_image_b64: Optional[str] = None
        self.result_target_name: Optional[str] = None
        self.result_filename: Optional[str] = None
        self.lock = threading.Lock()
        self.clients: list[WebSocket] = []
        self._udp_started = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending_pic_delete: Optional[Path] = None
        self._recent_targets: list[str] = []  # last 2 picks; excluded from next pick

        # Clean leftover
        pic = MEDIA_FOLDER / "picture.png"
        if pic.exists():
            pic.unlink()

    def set_loop(self, loop):
        self._loop = loop

    def start_udp(self):
        if self._udp_started:
            return
        self._udp_started = True
        t = threading.Thread(target=self._udp_listener, daemon=True)
        t.start()

    async def broadcast(self, msg: dict):
        """Send message to all connected WebSocket clients."""
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.clients:
                self.clients.remove(ws)

    def _schedule_broadcast(self, msg: dict):
        """Thread-safe broadcast via the event loop."""
        if self._loop and not self._loop.is_closed():
            logger.info(f"Broadcasting to {len(self.clients)} client(s): state={msg.get('state', '?')}")
            asyncio.run_coroutine_threadsafe(self.broadcast(msg), self._loop)
        else:
            logger.warning(f"No event loop for broadcast (clients={len(self.clients)})")

    # ── UDP listener ────────────────────────────────────────────────

    def _udp_listener(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", UDP_PORT))
        except PermissionError:
            logger.error(f"Cannot bind UDP port {UDP_PORT} (needs root for <1024)")
            return
        sock.settimeout(1.0)
        logger.info(f"Exhibition UDP listening on port {UDP_PORT}")

        while True:
            try:
                data, addr = sock.recvfrom(1024)
                msg = data.decode(errors="ignore").strip().lower()
                logger.info(f"Exhibition UDP recv: '{msg}' from {addr}")
                if msg == "start":
                    self._on_trigger()
            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"Exhibition UDP error: {e}")

    def _on_trigger(self):
        with self.lock:
            if self.state != State.IDLE:
                logger.info("Exhibition: ignoring trigger, not idle")
                return
            self.state = State.COUNTDOWN

        # Drop any stale picture.png left from a previous run so we don't
        # reprocess it while _cleanup_and_idle's delayed unlink is pending.
        pic = MEDIA_FOLDER / "picture.png"
        try:
            if pic.exists():
                pic.unlink()
                logger.info("Exhibition: cleared stale picture.png on trigger")
        except Exception:
            pass

        self._schedule_broadcast({"type": "state", "state": "countdown"})
        threading.Thread(target=self._wait_for_image, daemon=True).start()

    # ── Image polling ───────────────────────────────────────────────

    def _wait_for_image(self):
        pic_path = MEDIA_FOLDER / "picture.png"
        start = time.time()

        while (time.time() - start) < POLL_TIMEOUT_SECS:
            if pic_path.exists():
                size1 = pic_path.stat().st_size
                time.sleep(0.3)
                if pic_path.exists() and pic_path.stat().st_size == size1 and size1 > 0:
                    self._process_image(pic_path)
                    return
            time.sleep(0.5)

        logger.info("Exhibition: timeout waiting for picture.png")
        self._cleanup_and_idle(pic_path)

    # ── Processing ──────────────────────────────────────────────────

    def _process_image(self, pic_path: Path):
        try:
            from ..core.unified_pipeline import get_pipeline
            from ..swap.faceswap import get_face_swapper
            from ..matching.target_database import get_database
            from ..config_manager import get_config_manager
            from .routes import _build_variation_key

            pipeline = get_pipeline()
            swapper = get_face_swapper()
            database = get_database()
            config_mgr = get_config_manager()

            img = cv2.imread(str(pic_path))
            if img is None:
                logger.error("Exhibition: failed to read picture.png")
                self._cleanup_and_idle(pic_path)
                return

            source_bytes = cv2.imencode('.png', img)[1].tobytes()
            result = pipeline.analyze_from_bytes(source_bytes)

            if not result.face_detected:
                logger.info("Exhibition: no face detected")
                self._show_error_and_idle(pic_path)
                return

            key = _build_variation_key(result, config_mgr)
            all_targets = database.get_all_targets()
            eligible = [t for t in all_targets if t.variations]
            if not eligible:
                logger.error("Exhibition: no targets with variations")
                self._cleanup_and_idle(pic_path)
                return

            # Exclude the last 2 picks so 3 consecutive runs can't repeat a target.
            candidates = [t for t in eligible if (t.name or "unknown") not in self._recent_targets]
            if not candidates:
                candidates = eligible
            match_target = random.choice(candidates)
            picked_name = match_target.name or "unknown"
            self._recent_targets.append(picked_name)
            if len(self._recent_targets) > 2:
                self._recent_targets.pop(0)
            logger.info(f"Exhibition: picked={picked_name} recent={self._recent_targets}")

            processing_started = time.time()
            with self.lock:
                self.state = State.PROCESSING
            self._schedule_broadcast({
                "type": "state",
                "state": "processing",
                "target_name": match_target.name or "unknown",
                "targets": self._get_roulette_targets(),
            })

            filename, path, is_exact = match_target.get_best_match(key)
            target_path = match_target.folder_path / filename
            logger.info(f"Exhibition: target={match_target.name} variation={filename}")

            if not target_path.exists():
                logger.error(f"Exhibition: target image not found: {target_path}")
                self._cleanup_and_idle(pic_path)
                return

            with open(target_path, 'rb') as f:
                target_bytes = f.read()

            swap_result = swapper.swap_from_bytes(source_bytes, target_bytes)
            if not swap_result.success:
                logger.error(f"Exhibition: swap failed: {swap_result.error_message}")
                self._cleanup_and_idle(pic_path)
                return

            # Save result to both folders
            timestamp = int(time.time())
            target_name = match_target.name or "unknown"
            safe_name = "".join(c if c.isalnum() or c in "_ -" else "_" for c in target_name)

            # Archive folder (all generations, team clears daily)
            result_filename = f"{safe_name}_{timestamp}.png"
            result_path = RESULTS_FOLDER / result_filename
            with open(result_path, 'wb') as f:
                f.write(swap_result.result_bytes)

            # Latest folder (one per target, overwrites previous — used for carousel)
            latest_path = LATEST_FOLDER / f"{safe_name}.png"
            with open(latest_path, 'wb') as f:
                f.write(swap_result.result_bytes)

            logger.info(f"Exhibition: saved {result_path} + {latest_path}")

            # Encode for browser
            b64 = base64.b64encode(swap_result.result_bytes).decode()

            with self.lock:
                self.state = State.RESULT
                self.result_image_b64 = b64
                self.result_target_name = target_name
                self.result_filename = result_filename

            self._schedule_broadcast({
                "type": "state",
                "state": "result",
                "image": b64,
                "target_name": target_name,
                "is_error": False,
            })

            # Wait for any unfinished roulette spin + frontend result display.
            roulette_remaining = max(0.0, processing_started + ROULETTE_TOTAL_SECS - time.time())
            time.sleep(roulette_remaining + RESULT_DISPLAY_SECS)

            self._cleanup_and_idle(pic_path, delete_image=True)
            return

        except Exception as e:
            logger.exception(f"Exhibition processing error: {e}")

        self._cleanup_and_idle(pic_path)

    def _show_error_and_idle(self, pic_path: Path):
        """Show the static Error.jpg for ERROR_DISPLAY_SECS, then go idle."""
        try:
            if ERROR_IMAGE_PATH.exists():
                with open(ERROR_IMAGE_PATH, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()

                with self.lock:
                    self.state = State.RESULT
                    self.result_image_b64 = b64

                self._schedule_broadcast({
                    "type": "state",
                    "state": "result",
                    "image": b64,
                    "target_name": "error",
                    "is_error": True,
                })
                time.sleep(ERROR_DISPLAY_SECS)
            else:
                logger.warning(f"Exhibition: Error.jpg not found at {ERROR_IMAGE_PATH}")
        except Exception as e:
            logger.exception(f"Exhibition: error displaying error image: {e}")

        self._cleanup_and_idle(pic_path)

    def _cleanup_and_idle(self, pic_path: Path, delete_image: bool = True):
        # Build carousel data + broadcast idle. Deletion of picture.png is
        # deferred until the frontend sends "idle_ack" (so the file stays on
        # disk through any remaining roulette/result animation).
        carousel = self._get_carousel_data()

        with self.lock:
            self.state = State.IDLE
            self.result_image_b64 = None
            if delete_image:
                self._pending_pic_delete = pic_path
            else:
                self._pending_pic_delete = None

        self._schedule_broadcast({
            "type": "state",
            "state": "idle",
            "carousel": carousel,
        })
        logger.info("Exhibition: -> idle (awaiting idle_ack for pic delete)")

    def ack_idle(self):
        """Frontend has rendered idle/carousel — safe to drop picture.png."""
        with self.lock:
            pic = self._pending_pic_delete
            self._pending_pic_delete = None
        if pic is not None:
            try:
                if pic.exists():
                    pic.unlink()
                    logger.info("Exhibition: picture.png deleted after idle_ack")
            except Exception:
                pass

    def _get_roulette_targets(self) -> list:
        """Ordered list of target names with at least one variation (skip empties)."""
        from ..matching.target_database import get_database
        try:
            targets = get_database().get_all_targets()
        except Exception:
            return []
        return [{"name": t.name or "unknown"} for t in targets if t.variations]

    def _get_carousel_data(self) -> list:
        """Get carousel images from the latest folder, ordered by target database (admin UI order)."""
        from ..matching.target_database import get_database

        carousel = []
        try:
            targets = get_database().get_all_targets()
        except Exception:
            targets = []

        missing = []
        for target in targets:
            name = target.name or "unknown"
            safe_name = "".join(c if c.isalnum() or c in "_ -" else "_" for c in name)
            latest_path = LATEST_FOLDER / f"{safe_name}.png"
            if latest_path.exists():
                with open(latest_path, 'rb') as fh:
                    b64 = base64.b64encode(fh.read()).decode()
                carousel.append({"image": b64, "name": safe_name})
            else:
                missing.append(str(latest_path))
        logger.info(f"Exhibition carousel: {len(carousel)} found, {len(missing)} missing. LATEST_FOLDER={LATEST_FOLDER.resolve()}")
        if missing:
            logger.info(f"Exhibition carousel missing: {missing[:3]}")
        return carousel


# Reset singleton on module reload (--reload support)
ExhibitionState._instance = None


def get_exhibition_state() -> ExhibitionState:
    return ExhibitionState()


# ── Routes ──────────────────────────────────────────────────────────

@router.get("/config")
async def exhibition_config():
    """Display timings consumed by the frontend (loaded at server start)."""
    return DISPLAY_CONFIG


@router.websocket("/ws")
async def exhibition_ws(ws: WebSocket):
    await ws.accept()
    state = get_exhibition_state()
    state.set_loop(asyncio.get_event_loop())
    state.start_udp()
    state.clients.append(ws)

    # Send initial state
    carousel = state._get_carousel_data()
    await ws.send_json({
        "type": "state",
        "state": state.state.value,
        "carousel": carousel,
    })

    try:
        while True:
            data = await ws.receive_json()
            # Allow browser to trigger start (for testing)
            if data.get("action") == "start":
                state._on_trigger()
            elif data.get("action") == "idle_ack":
                state.ack_idle()
    except WebSocketDisconnect:
        if ws in state.clients:
            state.clients.remove(ws)
    except Exception:
        if ws in state.clients:
            state.clients.remove(ws)
