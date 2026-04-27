#!/usr/bin/env python3
"""
Exhibition Controller for Face Swap Installation.

Flow:
  IDLE: Slideshow of latest result per profession (target)
  UDP "start" received on port 123:
    -> Play countdown video/animation (4 seconds)
    -> picture.png saved in C:/Media folder
    -> If face detected: run face swap, show loading video, display result 5s
    -> If no face: back to slideshow
    -> Delete picture.png to re-arm the button

Usage:
  python exhibition.py [--port 123] [--media C:/Media] [--fullscreen]

Test (in another terminal):
  python test_exhibition.py            # sends UDP "start" + copies test image
  echo -n "start" | nc -u 127.0.0.1 123   # just send UDP trigger
"""

import os
import sys
import time
import math
import random
import socket
import threading
import logging
import argparse
from pathlib import Path
from enum import Enum

import cv2
import numpy as np
import pygame

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("exhibition")


class State(Enum):
    IDLE = "idle"
    COUNTDOWN = "countdown"
    WAITING_IMAGE = "waiting_image"
    PROCESSING = "processing"
    RESULT = "result"


def cv2_to_pygame(cv_img):
    """Convert OpenCV BGR image to a pygame Surface."""
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), rgb.shape[1::-1], "RGB")


class ExhibitionController:
    def __init__(self, args):
        self.udp_port = args.port
        self.media_folder = Path(args.media)
        self.results_folder = Path(args.results)
        self.latest_folder = Path("./latest-results")
        self.fullscreen = args.fullscreen
        self.countdown_video = args.countdown_video
        self.loading_video = args.loading_video
        self.result_display_secs = args.result_time
        self.slideshow_interval = args.slide_time
        self.image_poll_timeout = args.poll_timeout
        # Handle simulated resolution (scale down to fit screen, keep aspect ratio)
        if args.simulate_res:
            parts = args.simulate_res.lower().split("x")
            sim_w, sim_h = int(parts[0]), int(parts[1])
            # Scale down to fit within 900px tall (reasonable for dev screen)
            max_h = 900
            scale = max_h / sim_h
            self.window_width = int(sim_w * scale)
            self.window_height = max_h
            logger.info(f"Simulating {sim_w}x{sim_h} -> {self.window_width}x{self.window_height}")
        else:
            self.window_width = args.width
            self.window_height = args.height

        self.state = State.IDLE
        self.lock = threading.Lock()
        self.running = True

        # Display
        self.result_image = None  # cv2 BGR image
        self.result_start_time = 0

        # Carousel (latest result per target)
        self.carousel_images = []  # list of (cv2_img, target_name)
        self.carousel_index = 0
        self.carousel_last_switch = 0

        # Track last 2 selected targets to avoid 3 consecutive same picks
        self._recent_targets = []

        # Video captures (OpenCV VideoCapture)
        self.countdown_cap = None
        self.loading_cap = None
        self.countdown_start_time = 0

        # Crossfade transition
        self._transition_start = 0
        self._transition_duration = 0.6  # seconds
        self._prev_frame = None  # last frame before state change

        # Pipeline (lazy init)
        self._pipeline = None
        self._swapper = None
        self._database = None
        self._matcher = None
        self._config_mgr = None

        # Ensure folders
        self.media_folder.mkdir(parents=True, exist_ok=True)
        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.latest_folder.mkdir(parents=True, exist_ok=True)

        # Clean leftover picture.png
        pic = self.media_folder / "picture.png"
        if pic.exists():
            pic.unlink()

    # ── Pipeline lazy init ──────────────────────────────────────────

    def _init_pipeline(self):
        """Load ML models (called once on first use)."""
        if self._pipeline is not None:
            return

        logger.info("Loading ML models (first time)...")
        from app.core.unified_pipeline import get_pipeline
        from app.swap.faceswap import get_face_swapper
        from app.matching.target_database import get_database
        from app.matching.matcher import get_matcher
        from app.config_manager import get_config_manager

        self._pipeline = get_pipeline()
        self._swapper = get_face_swapper()
        self._database = get_database()
        self._matcher = get_matcher()
        self._config_mgr = get_config_manager()
        logger.info("Models loaded.")

    # ── UDP listener ────────────────────────────────────────────────

    def _udp_listener(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", self.udp_port))
        except PermissionError:
            logger.error(
                f"Cannot bind to port {self.udp_port} (needs root for <1024). "
                f"Try --port 12345 for testing."
            )
            return
        sock.settimeout(1.0)
        logger.info(f"UDP listening on port {self.udp_port}")

        while self.running:
            try:
                data, addr = sock.recvfrom(1024)
                msg = data.decode(errors="ignore").strip().lower()
                logger.info(f"UDP recv: '{msg}' from {addr}")
                if msg == "start":
                    self._on_start_trigger()
            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"UDP error: {e}")

    def _on_start_trigger(self):
        with self.lock:
            if self.state != State.IDLE:
                logger.info("Ignoring trigger – not idle")
                return
            self._start_transition()
            self.state = State.COUNTDOWN
            self.countdown_start_time = time.time()
            if self.countdown_video and os.path.isfile(self.countdown_video):
                self.countdown_cap = cv2.VideoCapture(self.countdown_video)

        threading.Thread(target=self._wait_for_image, daemon=True).start()

    # ── Image polling ───────────────────────────────────────────────

    def _wait_for_image(self):
        pic_path = self.media_folder / "picture.png"
        start = time.time()

        while self.running and (time.time() - start) < self.image_poll_timeout:
            if pic_path.exists():
                size1 = pic_path.stat().st_size
                time.sleep(0.3)
                if pic_path.exists() and pic_path.stat().st_size == size1 and size1 > 0:
                    self._process_image(pic_path)
                    return
            time.sleep(0.5)

        logger.info("Timeout waiting for picture.png – back to idle")
        self._cleanup_and_idle(pic_path)

    # ── Face swap processing ────────────────────────────────────────

    def _start_transition(self):
        """Capture current screen and start crossfade."""
        self._transition_start = time.time()

    def _process_image(self, pic_path: Path):
        with self.lock:
            self._start_transition()
            self.state = State.PROCESSING
            if self.loading_video and os.path.isfile(self.loading_video):
                self.loading_cap = cv2.VideoCapture(self.loading_video)

        try:
            self._init_pipeline()

            img = cv2.imread(str(pic_path))
            if img is None:
                logger.error("Failed to read picture.png")
                self._cleanup_and_idle(pic_path)
                return

            source_bytes = cv2.imencode('.png', img)[1].tobytes()

            # Step 1: Analyze face
            result = self._pipeline.analyze_from_bytes(source_bytes)

            if not result.face_detected:
                logger.info("No face detected – back to idle")
                self._cleanup_and_idle(pic_path)
                return

            # Step 2: Pick a random target, then find best variation within it
            from app.api.routes import _build_variation_key
            key = _build_variation_key(result, self._config_mgr)

            targets = self._database.get_all_targets()
            if not targets:
                logger.error("No targets in database")
                self._cleanup_and_idle(pic_path)
                return

            # Random target selection, excluding last 2 picks (if possible)
            candidates = [t for t in targets if t.name not in self._recent_targets]
            if not candidates:
                candidates = targets
            match_target = random.choice(candidates)
            self._recent_targets.append(match_target.name)
            if len(self._recent_targets) > 2:
                self._recent_targets.pop(0)
            filename, path, is_exact = match_target.get_best_match(key)
            target_path = match_target.folder_path / filename
            logger.info(f"Randomly selected target: {match_target.name} (variation: {filename})")

            if not target_path.exists():
                logger.error(f"Target image not found: {target_path}")
                self._cleanup_and_idle(pic_path)
                return

            # Step 3: Face swap
            with open(target_path, 'rb') as f:
                target_bytes = f.read()

            swap_result = self._swapper.swap_from_bytes(source_bytes, target_bytes)

            if not swap_result.success:
                logger.error(f"Swap failed: {swap_result.error_message}")
                self._cleanup_and_idle(pic_path)
                return

            # Decode result
            result_arr = np.frombuffer(swap_result.result_bytes, np.uint8)
            result_img = cv2.imdecode(result_arr, cv2.IMREAD_COLOR)

            # Save to both folders
            timestamp = int(time.time())
            target_name = match_target.name if match_target else "unknown"
            safe_name = "".join(c if c.isalnum() or c in "_ -" else "_" for c in target_name)

            # Archive folder (all generations, team clears daily)
            result_filename = f"{safe_name}_{timestamp}.png"
            result_path = self.results_folder / result_filename
            cv2.imwrite(str(result_path), result_img)

            # Latest folder (one per target, overwrites — used for carousel)
            latest_path = self.latest_folder / f"{safe_name}.png"
            cv2.imwrite(str(latest_path), result_img)
            logger.info(f"Result saved: {result_path} + {latest_path}")

            # Show result
            with self.lock:
                self._start_transition()
                self.result_image = result_img
                self.result_start_time = time.time()
                self.state = State.RESULT
                self.loading_cap = None

            # Hold result on screen
            time.sleep(self.result_display_secs)

            logger.info("Result display done – back to main screen")

        except Exception as e:
            logger.exception(f"Processing error: {e}")

        self._cleanup_and_idle(pic_path)

    def _cleanup_and_idle(self, pic_path: Path):
        try:
            if pic_path.exists():
                pic_path.unlink()
                logger.info("Deleted picture.png")
        except Exception as e:
            logger.error(f"Error deleting picture.png: {e}")

        # Refresh carousel before going idle so new result shows up
        self._refresh_carousel()

        with self.lock:
            self._start_transition()
            self.state = State.IDLE
            self.countdown_cap = None
            self.loading_cap = None
            self.result_image = None
        logger.info("State -> IDLE (carousel)" if self.carousel_images else "State -> IDLE (waiting screen)")

    # ── Carousel ────────────────────────────────────────────────────

    def _refresh_carousel(self):
        """Load carousel from latest folder (one image per target)."""
        images = []
        for f in sorted(self.latest_folder.glob("*.png")):
            img = cv2.imread(str(f))
            if img is not None:
                images.append((img, f.stem))

        self.carousel_images = images
        self.carousel_index = 0
        self.carousel_last_switch = time.time()
        logger.info(f"Carousel: {len(images)} images from {self.latest_folder}")

    # ── Pygame rendering helpers ────────────────────────────────────

    def _render_text(self, screen, text, y_offset=0, size=72, color=(255, 255, 255)):
        """Render centered text on screen."""
        font = pygame.font.SysFont("Arial", size, bold=True)
        surf = font.render(text, True, color)
        rect = surf.get_rect(center=(self.window_width // 2, self.window_height // 2 + y_offset))
        screen.blit(surf, rect)

    def _render_image(self, screen, cv_img):
        """Render a cv2 image centered on screen, maintaining aspect ratio."""
        h, w = cv_img.shape[:2]
        scale = min(self.window_width / w, self.window_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        surf = cv2_to_pygame(resized)
        x = (self.window_width - new_w) // 2
        y = (self.window_height - new_h) // 2
        screen.fill((0, 0, 0))
        screen.blit(surf, (x, y))

    def _render_countdown(self, screen, elapsed):
        """Render countdown animation."""
        screen.fill((20, 20, 20))
        cx, cy = self.window_width // 2, self.window_height // 2
        remaining = max(0, 4 - int(elapsed))

        # Progress arc
        angle = 360 * (elapsed / 4.0)
        frac = elapsed - int(elapsed)
        radius = int(100 + 20 * math.sin(frac * math.pi * 2))

        # Outer ring
        pygame.draw.circle(screen, (0, 200, 255), (cx, cy), radius, 4)

        # Progress arc (draw as filled wedge)
        if angle > 0:
            points = [(cx, cy)]
            for a in range(0, int(angle) + 1, 2):
                rad = math.radians(a - 90)
                px = cx + int((radius + 20) * math.cos(rad))
                py = cy + int((radius + 20) * math.sin(rad))
                points.append((px, py))
            if len(points) > 2:
                pygame.draw.polygon(screen, (0, 255, 100), points, 0)
                # Redraw center to make it a ring
                pygame.draw.circle(screen, (20, 20, 20), (cx, cy), radius - 5)
                pygame.draw.circle(screen, (0, 200, 255), (cx, cy), radius, 4)

        # Number
        text = str(remaining) if remaining > 0 else "!"
        font = pygame.font.SysFont("Arial", 120, bold=True)
        surf = font.render(text, True, (255, 255, 255))
        rect = surf.get_rect(center=(cx, cy))
        screen.blit(surf, rect)

    def _render_processing(self, screen, elapsed):
        """Render processing/loading animation."""
        screen.fill((20, 20, 20))
        cx, cy = self.window_width // 2, self.window_height // 2

        # Spinning dots
        num_dots = 8
        for i in range(num_dots):
            angle = (2 * math.pi * i / num_dots) + elapsed * 2
            dx = int(60 * math.cos(angle))
            dy = int(60 * math.sin(angle))
            brightness = int(255 * ((i + 1) / num_dots))
            pygame.draw.circle(screen, (brightness, brightness, 0), (cx + dx, cy + dy), 10)

        # Text
        dots = "." * (int(elapsed * 2) % 4)
        self._render_text(screen, f"Generating{dots}", y_offset=100, size=36, color=(200, 200, 200))

    def _read_video_frame_pygame(self, cap, screen):
        """Read a video frame and render it. Returns True if frame was rendered."""
        if cap is None or not cap.isOpened():
            return False
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if ret:
            self._render_image(screen, frame)
            return True
        return False

    # ── Main display loop ───────────────────────────────────────────

    def _render_frame(self, screen):
        """Render the current frame based on state, with crossfade transitions."""
        now = time.time()

        with self.lock:
            state = self.state

        # Check if we're in a crossfade transition
        fade_alpha = 1.0
        in_transition = False
        if self._transition_start > 0:
            elapsed_t = now - self._transition_start
            if elapsed_t < self._transition_duration:
                fade_alpha = elapsed_t / self._transition_duration
                in_transition = True
            else:
                self._transition_start = 0
                self._prev_frame = None

        # Capture the current frame to a surface for blending
        if in_transition and self._prev_frame is not None:
            # Render the new state to a temporary surface
            temp = pygame.Surface((self.window_width, self.window_height))
            self._render_state(temp, state, now)
            # Blend: prev_frame fades out, new frame fades in
            self._prev_frame.set_alpha(int(255 * (1.0 - fade_alpha)))
            temp.set_alpha(int(255 * fade_alpha))
            screen.fill((0, 0, 0))
            screen.blit(self._prev_frame, (0, 0))
            screen.blit(temp, (0, 0))
        else:
            # Save current frame for future transitions
            self._render_state(screen, state, now)
            self._prev_frame = screen.copy()

    def _render_state(self, screen, state, now):
        """Render a specific state to the given surface."""
        if state == State.IDLE:
            if not self.carousel_images:
                screen.fill((30, 30, 30))
                self._render_text(screen, "FACE SWAP", y_offset=-30, size=72)
                self._render_text(screen, "Waiting for button press...", y_offset=40, size=28, color=(180, 180, 180))
                return

            # Simple carousel: cycle through latest result per target
            if now - self.carousel_last_switch > self.slideshow_interval:
                self.carousel_index = (self.carousel_index + 1) % len(self.carousel_images)
                self.carousel_last_switch = now

            img, _ = self.carousel_images[self.carousel_index]
            self._render_image(screen, img)

        elif state == State.COUNTDOWN:
            elapsed = now - self.countdown_start_time
            with self.lock:
                cap = self.countdown_cap
            if not self._read_video_frame_pygame(cap, screen):
                self._render_countdown(screen, elapsed)

        elif state == State.WAITING_IMAGE:
            screen.fill((30, 30, 30))
            self._render_text(screen, "Capturing...", y_offset=-20, size=54)
            self._render_text(screen, "Please hold still", y_offset=30, size=28, color=(180, 180, 180))

        elif state == State.PROCESSING:
            elapsed = now - self.countdown_start_time
            with self.lock:
                cap = self.loading_cap
            if not self._read_video_frame_pygame(cap, screen):
                self._render_processing(screen, elapsed)

        elif state == State.RESULT:
            with self.lock:
                img = self.result_image
            if img is not None:
                self._render_image(screen, img)
            else:
                screen.fill((30, 30, 30))
                self._render_text(screen, "Result", size=54)

    # ── Run ─────────────────────────────────────────────────────────

    def run(self):
        """Main entry point."""
        logger.info("Exhibition Controller starting...")

        # Load carousel from any existing results
        self._refresh_carousel()

        # Start UDP listener thread
        threading.Thread(target=self._udp_listener, daemon=True).start()

        # Pre-load models in background
        threading.Thread(target=self._init_pipeline, daemon=True).start()

        # Initialize pygame
        pygame.init()
        pygame.mouse.set_visible(False)

        if self.fullscreen:
            # True borderless fullscreen – no title bar, no menu bar
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.NOFRAME)
            self.window_width, self.window_height = screen.get_size()
        else:
            screen = pygame.display.set_mode((self.window_width, self.window_height), pygame.RESIZABLE)

        pygame.display.set_caption("Exhibition")
        clock = pygame.time.Clock()

        logger.info(f"Display: {self.window_width}x{self.window_height} (fullscreen={self.fullscreen})")
        logger.info(f"UDP port: {self.udp_port}")
        logger.info(f"Media folder: {self.media_folder}")
        logger.info(f"Results folder: {self.results_folder}")
        logger.info("Press 'q' or ESC to quit, 's' to simulate start trigger")

        try:
            while self.running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            self.running = False
                        elif event.key == pygame.K_s:
                            self._on_start_trigger()

                self._render_frame(screen)
                pygame.display.flip()
                clock.tick(30)  # 30 fps

        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            pygame.quit()
            logger.info("Exhibition Controller stopped.")


def main():
    parser = argparse.ArgumentParser(description="Exhibition Controller for Face Swap")
    parser.add_argument("--port", type=int, default=123,
                        help="UDP listen port (default: 123)")
    parser.add_argument("--media", type=str, default="C:/Media",
                        help="Folder where camera saves picture.png")
    parser.add_argument("--results", type=str, default="./results",
                        help="Folder to store generated results")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Run in true borderless fullscreen")
    parser.add_argument("--countdown-video", type=str, default="Countdown.mp4",
                        help="Video to play during countdown/waiting for picture (default: Countdown.mp4)")
    parser.add_argument("--loading-video", type=str, default="Loop.mp4",
                        help="Video to loop during AI generation (default: Loop.mp4)")
    parser.add_argument("--result-time", type=float, default=5.0,
                        help="Seconds to display result (default: 5)")
    parser.add_argument("--slide-time", type=float, default=3.0,
                        help="Seconds per slideshow image (default: 3)")
    parser.add_argument("--poll-timeout", type=float, default=15.0,
                        help="Max seconds to wait for picture.png (default: 15)")
    parser.add_argument("--width", type=int, default=1280,
                        help="Window width (default: 1280)")
    parser.add_argument("--height", type=int, default=720,
                        help="Window height (default: 720)")
    parser.add_argument("--simulate-res", type=str, default=None,
                        help="Simulate a target resolution e.g. '2160x3840'. "
                             "Scales down to fit your screen while keeping aspect ratio.")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    controller = ExhibitionController(args)
    controller.run()


if __name__ == "__main__":
    main()
