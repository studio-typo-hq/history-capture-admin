"""Shared utilities for face analysis pipeline."""

import numpy as np
import cv2
from typing import Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class Point:
    """A 2D point with x, y coordinates."""
    x: float
    y: float

    def to_tuple(self) -> Tuple[int, int]:
        """Convert to integer tuple for OpenCV."""
        return (int(self.x), int(self.y))

    def distance_to(self, other: "Point") -> float:
        """Calculate Euclidean distance to another point."""
        return np.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)


def get_landmark_point(landmarks, index: int, image_width: int, image_height: int) -> Point:
    """Extract a landmark as a Point from MediaPipe landmarks."""
    lm = landmarks.landmark[index]
    return Point(x=lm.x * image_width, y=lm.y * image_height)


def calculate_iris_diameter(landmarks, image_width: int, image_height: int) -> Optional[float]:
    """
    Calculate iris diameter in pixels using MediaPipe iris landmarks.

    Iris landmarks (with refine_landmarks=True):
    - Left iris: 468-472 (center at 468)
    - Right iris: 473-477 (center at 473)

    Returns average iris diameter in pixels, or None if not available.
    """
    try:
        # Check if iris landmarks are available (index 468+)
        if len(landmarks.landmark) < 478:
            return None

        # Left iris points (468 center, 469-472 edges)
        left_iris_left = get_landmark_point(landmarks, 469, image_width, image_height)
        left_iris_right = get_landmark_point(landmarks, 471, image_width, image_height)
        left_diameter = left_iris_left.distance_to(left_iris_right)

        # Right iris points (473 center, 474-477 edges)
        right_iris_left = get_landmark_point(landmarks, 474, image_width, image_height)
        right_iris_right = get_landmark_point(landmarks, 476, image_width, image_height)
        right_diameter = right_iris_left.distance_to(right_iris_right)

        # Return average
        return (left_diameter + right_diameter) / 2
    except (IndexError, AttributeError):
        return None


def pixels_to_mm(pixels: float, iris_diameter_px: Optional[float], iris_diameter_mm: float = 12.2) -> Optional[float]:
    """
    Convert pixels to millimeters using iris as reference.

    Average human iris diameter is approximately 12.2mm.

    Args:
        pixels: Measurement in pixels
        iris_diameter_px: Iris diameter in pixels (for calibration)
        iris_diameter_mm: Reference iris diameter in mm (default 12.2)

    Returns:
        Measurement in mm, or None if calibration not available
    """
    if iris_diameter_px is None or iris_diameter_px <= 0:
        return None

    mm_per_pixel = iris_diameter_mm / iris_diameter_px
    return pixels * mm_per_pixel


def create_convex_mask(image_shape: Tuple[int, int], points: List[Point]) -> np.ndarray:
    """Create a binary mask from a convex hull of points."""
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    pts = np.array([p.to_tuple() for p in points], dtype=np.int32)
    hull = cv2.convexHull(pts)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def extract_dominant_color(image: np.ndarray, mask: np.ndarray, n_clusters: int = 3) -> Tuple[int, int, int]:
    """
    Extract dominant skin color using K-means clustering.

    Args:
        image: BGR image
        mask: Binary mask of region to sample
        n_clusters: Number of clusters for K-means

    Returns:
        Dominant color as (B, G, R) tuple
    """
    from sklearn.cluster import KMeans

    # Get masked pixels
    pixels = image[mask > 0]

    if len(pixels) < n_clusters:
        # Not enough pixels, return mean
        return tuple(map(int, pixels.mean(axis=0))) if len(pixels) > 0 else (128, 128, 128)

    # K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(pixels)

    # Find largest cluster
    labels, counts = np.unique(kmeans.labels_, return_counts=True)
    dominant_idx = labels[np.argmax(counts)]
    dominant_color = kmeans.cluster_centers_[dominant_idx]

    return tuple(map(int, dominant_color))


def bgr_to_lab(bgr_color: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """Convert BGR color to CIELAB color space."""
    # Create a 1x1 image with the color
    pixel = np.uint8([[list(bgr_color)]])
    lab_pixel = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)
    L, a, b = lab_pixel[0, 0]

    # OpenCV LAB ranges: L [0,255], a [0,255], b [0,255]
    # Convert to standard LAB: L [0,100], a [-128,127], b [-128,127]
    L = float(L) * 100 / 255
    a = float(a) - 128
    b = float(b) - 128

    return (L, a, b)


def calculate_ita(L: float, b: float) -> float:
    """
    Calculate Individual Typology Angle (ITA) from LAB values.

    ITA = arctan((L - 50) / b) * (180 / pi)

    Higher ITA = lighter skin
    Lower ITA = darker skin
    """
    if b == 0:
        b = 0.001  # Avoid division by zero

    ita = np.arctan((L - 50) / b) * (180 / np.pi)
    return ita


def bgr_to_hex(bgr_color: Tuple[int, int, int]) -> str:
    """Convert BGR color to hex string."""
    b, g, r = bgr_color
    return f"#{r:02x}{g:02x}{b:02x}"


def bgr_to_rgb(bgr_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Convert BGR to RGB."""
    return (bgr_color[2], bgr_color[1], bgr_color[0])
