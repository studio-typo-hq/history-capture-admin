"""
Target matching algorithm using weighted distance.

With folder-based targets:
- Each target has a folder with variations
- Variations are keyed by numeric parameters (skin_tone, glasses, facial_hair, face_shape)
- Find exact variation match or fallback to target default
"""

import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

from ..config import MATCHING_WEIGHTS
from .target_database import Target, Variation, VariationKey, get_database

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Result from target matching."""
    target: Optional[Target]
    filename: str
    path: str
    is_exact_match: bool
    distance: float  # 0 = perfect, 1 = worst
    confidence: float  # 0-1, higher is better
    match_type: str  # exact, near_exact, good, acceptable, fallback

    def to_dict(self) -> dict:
        result = {
            "distance": float(round(self.distance, 3)),
            "confidence": float(round(self.confidence, 3)),
            "match_type": str(self.match_type),
            "is_exact_match": bool(self.is_exact_match),
            "filename": str(self.filename),
            "path": str(self.path),
        }

        if self.target:
            result["target"] = {
                "id": str(self.target.id),
                "name": str(self.target.name),
                "folder": str(self.target.folder),
            }

        return result


class AttributeMatcher:
    """
    Finds the best matching target using weighted distance.

    All parameters are numeric:
    - skin_tone: 1-10 (Monk scale) - highest weight
    - glasses: 0 or 1
    - facial_hair: 0-4
    - face_shape: 0-4
    """

    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or MATCHING_WEIGHTS.copy()
        self.database = get_database()

    def calculate_distance(
        self,
        user_key: VariationKey,
        target_key: VariationKey
    ) -> float:
        """
        Calculate weighted distance between user and target attributes.
        Lower distance = better match.
        """
        distance = 0.0

        # Skin tone distance (normalized 0-1 from 1-10 scale)
        skin_diff = abs(user_key.skin_tone - target_key.skin_tone)
        skin_distance = skin_diff / 9.0  # Max diff is 9
        distance += self.weights.get('skin_tone', 0.5) * skin_distance

        # Glasses distance (binary)
        glasses_distance = 0.0 if user_key.glasses == target_key.glasses else 1.0
        distance += self.weights.get('glasses', 0.25) * glasses_distance

        # Facial hair distance (0-4 scale)
        fh_diff = abs(user_key.facial_hair - target_key.facial_hair)
        fh_distance = fh_diff / 4.0  # Max diff is 4
        distance += self.weights.get('facial_hair', 0.15) * fh_distance

        # Face shape distance (0-4 scale)
        fs_diff = abs(user_key.face_shape - target_key.face_shape)
        fs_distance = fs_diff / 4.0  # Max diff is 4
        distance += self.weights.get('face_shape', 0.1) * fs_distance

        return distance

    def _classify_match_type(self, distance: float, is_exact: bool) -> str:
        """Classify match quality based on distance."""
        if is_exact and distance == 0:
            return "exact"
        elif distance < 0.1:
            return "near_exact"
        elif distance < 0.3:
            return "good"
        elif distance < 0.5:
            return "acceptable"
        else:
            return "fallback"

    def find_best_in_target(
        self,
        target_id: str,
        user_key: VariationKey
    ) -> MatchResult:
        """Find the best matching image within a specific target."""
        target = self.database.get_target(target_id)

        if not target:
            logger.warning(f"Target not found: {target_id}")
            return MatchResult(
                target=None,
                filename="",
                path="",
                is_exact_match=False,
                distance=1.0,
                confidence=0.0,
                match_type="none"
            )

        # Try exact variation match
        filename, path, is_exact = target.get_best_match(user_key)

        # Calculate distance
        if is_exact:
            distance = 0.0
        else:
            # Find closest variation to estimate distance
            if target.variations:
                distances = []
                for var in target.variations.values():
                    d = self.calculate_distance(user_key, var.key)
                    distances.append(d)
                distance = min(distances) if distances else 0.5
            else:
                distance = 0.5

        confidence = max(0.0, 1.0 - distance)
        match_type = self._classify_match_type(distance, is_exact)

        logger.info(
            f"Match in target {target.name}: {filename} "
            f"(exact={is_exact}, distance={distance:.3f})"
        )

        return MatchResult(
            target=target,
            filename=filename,
            path=path,
            is_exact_match=is_exact,
            distance=distance,
            confidence=confidence,
            match_type=match_type
        )

    def find_best_across_targets(
        self,
        user_key: VariationKey
    ) -> MatchResult:
        """Find the best matching image across all targets."""
        targets = self.database.get_all_targets()

        if not targets:
            logger.warning("No targets in database")
            return MatchResult(
                target=None,
                filename="",
                path="",
                is_exact_match=False,
                distance=1.0,
                confidence=0.0,
                match_type="none"
            )

        # First pass: look for exact variation matches
        for target in targets:
            variation = target.get_variation(user_key)
            if variation:
                logger.info(f"Exact match found in target {target.name}")
                return MatchResult(
                    target=target,
                    filename=variation.filename,
                    path=f"{target.folder}/{variation.filename}",
                    is_exact_match=True,
                    distance=0.0,
                    confidence=1.0,
                    match_type="exact"
                )

        # Second pass: find closest variation
        best_result = None
        best_distance = float('inf')

        for target in targets:
            for var in target.variations.values():
                distance = self.calculate_distance(user_key, var.key)
                if distance < best_distance:
                    best_distance = distance
                    best_result = (target, var.filename, f"{target.folder}/{var.filename}", distance)

        if best_result:
            target, filename, path, distance = best_result
            confidence = max(0.0, 1.0 - distance)
            match_type = self._classify_match_type(distance, False)

            logger.info(f"Best variation match: {filename} (distance={distance:.3f})")

            return MatchResult(
                target=target,
                filename=filename,
                path=path,
                is_exact_match=False,
                distance=distance,
                confidence=confidence,
                match_type=match_type
            )

        # Fallback: return first target's default
        target = targets[0]
        return MatchResult(
            target=target,
            filename=target.default_image,
            path=target.default_path,
            is_exact_match=False,
            distance=0.5,
            confidence=0.5,
            match_type="fallback"
        )

    def find_matches_for_attributes(
        self,
        skin_tone: int,
        glasses: int,
        facial_hair: int,
        face_shape: int,
        target_id: str = None
    ) -> MatchResult:
        """
        Find best match for numeric attribute values.
        """
        user_key = VariationKey(
            skin_tone=skin_tone,
            glasses=glasses,
            facial_hair=facial_hair,
            face_shape=face_shape
        )

        if target_id:
            return self.find_best_in_target(target_id, user_key)
        else:
            return self.find_best_across_targets(user_key)


def get_matcher() -> AttributeMatcher:
    """Get a new AttributeMatcher instance."""
    return AttributeMatcher()
