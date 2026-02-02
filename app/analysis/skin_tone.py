"""Skin tone classification module using ITA angle and Monk Skin Tone Scale."""

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, Tuple, List
from sklearn.cluster import KMeans

from .utils import Point, get_landmark_point, bgr_to_lab, calculate_ita


# Landmark indices for skin sampling regions (avoid eyes, mouth, eyebrows)
# Forehead, cheeks, nose bridge
SKIN_SAMPLE_LANDMARKS = {
    'forehead': [10, 67, 109, 108, 151, 337, 299, 297],
    'left_cheek': [50, 101, 116, 117, 118, 119, 100, 47],
    'right_cheek': [280, 330, 345, 346, 347, 348, 329, 277],
    'nose_bridge': [6, 197, 195, 5],
    'chin': [152, 175, 199, 200],
}

# Landmarks to exclude (eyes, mouth, eyebrows)
EXCLUDE_REGIONS = {
    'left_eye': [33, 133, 160, 159, 158, 157, 173, 246, 161, 163, 144, 145, 153, 154, 155],
    'right_eye': [362, 382, 381, 380, 374, 373, 390, 249, 263, 388, 387, 386, 385, 384],
    'mouth': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
    'left_eyebrow': [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    'right_eyebrow': [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
}


@dataclass
class SkinToneResult:
    """Results from skin tone classification."""
    # Color values
    dominant_color_bgr: Tuple[int, int, int]
    dominant_color_rgb: Tuple[int, int, int]
    dominant_color_hex: str
    lab_values: Tuple[float, float, float]  # L*, a*, b*

    # ITA Classification (primary)
    ita_angle: float
    ita_category: str  # Very Light, Light, Intermediate, Tan, Brown, Dark
    ita_category_index: int  # 0-5 index for matrix matching

    # Monk Skin Tone Scale (1-10) - legacy, kept for backwards compatibility
    monk_scale: int
    monk_description: str

    # Sampling info
    sample_points: List[Tuple[int, int]]
    skin_mask: Optional[np.ndarray] = None

    def __str__(self) -> str:
        return f"Skin: {self.ita_category} (ITA: {self.ita_angle:.1f}, Index: {self.ita_category_index})"


# Monk Skin Tone Scale descriptions
MONK_SCALE_DESCRIPTIONS = {
    1: "Very light, pale",
    2: "Light",
    3: "Light-medium",
    4: "Medium-light",
    5: "Medium",
    6: "Medium-tan",
    7: "Tan-brown",
    8: "Brown",
    9: "Dark brown",
    10: "Deep brown-black",
}

# ITA angle to category mapping
ITA_CATEGORIES = [
    (55, "Very Light"),    # ITA > 55
    (41, "Light"),         # 41 < ITA <= 55
    (28, "Intermediate"),  # 28 < ITA <= 41
    (10, "Tan"),           # 10 < ITA <= 28
    (-30, "Brown"),        # -30 < ITA <= 10
    (-90, "Dark"),         # ITA <= -30
]


class SkinToneClassifier:
    """Classify skin tone using CIELAB color space and ITA angle."""

    def __init__(self):
        self.n_clusters = 3  # For K-means color extraction

    def detect(self, image: np.ndarray, landmarks) -> SkinToneResult:
        """
        Classify skin tone from face image.

        Args:
            image: BGR image
            landmarks: MediaPipe face landmarks

        Returns:
            SkinToneResult with classification
        """
        height, width = image.shape[:2]

        # Create skin sampling mask
        skin_mask, sample_points = self._create_skin_mask(image, landmarks, width, height)

        # Extract dominant skin color
        dominant_bgr = self._extract_dominant_color(image, skin_mask)

        # Convert to LAB
        lab_values = bgr_to_lab(dominant_bgr)
        L, a, b = lab_values

        # Calculate ITA angle
        ita = calculate_ita(L, b)

        # Classify ITA category and get index
        ita_category, ita_category_index = self._classify_ita_with_index(ita)

        # Map to Monk Scale (legacy, kept for backwards compatibility)
        monk_scale = self._ita_to_monk_scale(ita)
        monk_description = MONK_SCALE_DESCRIPTIONS.get(monk_scale, "Unknown")

        # Convert BGR to RGB and hex
        dominant_rgb = (dominant_bgr[2], dominant_bgr[1], dominant_bgr[0])
        dominant_hex = '#{:02x}{:02x}{:02x}'.format(*dominant_rgb)

        return SkinToneResult(
            dominant_color_bgr=dominant_bgr,
            dominant_color_rgb=dominant_rgb,
            dominant_color_hex=dominant_hex,
            lab_values=lab_values,
            ita_angle=ita,
            ita_category=ita_category,
            ita_category_index=ita_category_index,
            monk_scale=monk_scale,
            monk_description=monk_description,
            sample_points=sample_points,
            skin_mask=None,  # Don't store mask to save memory
        )

    def _create_skin_mask(self, image: np.ndarray, landmarks, width: int, height: int) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Create mask for skin sampling regions, excluding eyes/mouth."""
        mask = np.zeros((height, width), dtype=np.uint8)
        sample_points = []

        # Add sample regions
        for region_name, indices in SKIN_SAMPLE_LANDMARKS.items():
            points = []
            for idx in indices:
                try:
                    pt = get_landmark_point(landmarks, idx, width, height)
                    points.append(pt.to_tuple())
                    sample_points.append(pt.to_tuple())
                except (IndexError, AttributeError):
                    continue

            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32)
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(mask, hull, 255)

        # Create exclusion mask
        exclude_mask = np.zeros((height, width), dtype=np.uint8)
        for region_name, indices in EXCLUDE_REGIONS.items():
            points = []
            for idx in indices:
                try:
                    pt = get_landmark_point(landmarks, idx, width, height)
                    points.append(pt.to_tuple())
                except (IndexError, AttributeError):
                    continue

            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32)
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(exclude_mask, hull, 255)

        # Dilate exclusion mask to be safe
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        exclude_mask = cv2.dilate(exclude_mask, kernel)

        # Subtract exclusion from sample mask
        mask = cv2.subtract(mask, exclude_mask)

        # Additional skin color filtering using YCrCb
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

        # Combine landmark mask with color mask
        mask = cv2.bitwise_and(mask, skin_ycrcb_mask)

        return mask, sample_points

    def _extract_dominant_color(self, image: np.ndarray, mask: np.ndarray) -> Tuple[int, int, int]:
        """Extract dominant skin color using K-means clustering."""
        pixels = image[mask > 0]

        if len(pixels) < self.n_clusters:
            # Not enough pixels, return mean
            if len(pixels) > 0:
                return tuple(map(int, pixels.mean(axis=0)))
            return (150, 120, 100)  # Default fallback

        # K-means clustering
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        kmeans.fit(pixels)

        # Find the cluster that's most "skin-like"
        # Skin typically has higher R than B, moderate saturation
        centers = kmeans.cluster_centers_
        labels, counts = np.unique(kmeans.labels_, return_counts=True)

        # Score each cluster based on size and skin-likelihood
        best_score = -1
        best_center = centers[0]

        for i, center in enumerate(centers):
            b, g, r = center

            # Skin typically: R > G > B or R > B
            skin_score = 0
            if r > b:
                skin_score += 1
            if r > g:
                skin_score += 0.5

            # Weight by cluster size
            cluster_size = counts[np.where(labels == i)[0][0]] if i in labels else 0
            score = skin_score * cluster_size

            if score > best_score:
                best_score = score
                best_center = center

        return tuple(map(int, best_center))

    def _classify_ita(self, ita: float) -> str:
        """Classify ITA angle into category."""
        for threshold, category in ITA_CATEGORIES:
            if ita > threshold:
                return category
        return "Dark"

    def _classify_ita_with_index(self, ita: float) -> Tuple[str, int]:
        """Classify ITA angle into category and return both category name and index."""
        for i, (threshold, category) in enumerate(ITA_CATEGORIES):
            if ita > threshold:
                return category, i
        return "Dark", len(ITA_CATEGORIES) - 1

    def _ita_to_monk_scale(self, ita: float) -> int:
        """
        Map ITA angle to Monk Skin Tone Scale (1-10).

        ITA ranges (approximate):
        - > 55: MST 1 (Very light)
        - 41-55: MST 2-3 (Light)
        - 28-41: MST 3-4 (Light-medium)
        - 10-28: MST 4-5 (Medium)
        - -10 to 10: MST 5-6 (Medium-tan)
        - -30 to -10: MST 6-7 (Tan-brown)
        - -55 to -30: MST 7-8 (Brown)
        - < -55: MST 9-10 (Dark brown-black)
        """
        if ita > 60:
            return 1
        elif ita > 50:
            return 2
        elif ita > 40:
            return 3
        elif ita > 30:
            return 4
        elif ita > 15:
            return 5
        elif ita > 0:
            return 6
        elif ita > -15:
            return 7
        elif ita > -35:
            return 8
        elif ita > -55:
            return 9
        else:
            return 10
