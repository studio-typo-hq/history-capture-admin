"""
Configuration Manager for user-configurable attribute ranges.

Manages attribute configuration for:
- Skin tone (ITA angle buckets)
- Glasses (confidence threshold)
- Facial hair (coverage percentage buckets)
- Face shape (length-width ratio buckets)

Each attribute has:
- metric: the raw measurement being classified
- metric_range: [min, max] possible values
- unit: display unit (%, degrees, etc.)
- buckets: list of {label, min, max, color?} defining each category
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

# Default configuration with threshold-based buckets
DEFAULT_CONFIG = {
    "version": "2.0",
    "updated": None,
    "attributes": {
        "skin_tone": {
            "metric": "ita_angle",
            "metric_range": [-90, 60],
            "unit": "degrees",
            "buckets": [
                {"label": "Very Light", "min": 55, "max": 60, "color": "#f6ede4"},
                {"label": "Light", "min": 41, "max": 55, "color": "#e8d4c4"},
                {"label": "Intermediate", "min": 28, "max": 41, "color": "#d0b896"},
                {"label": "Tan", "min": 10, "max": 28, "color": "#b8956d"},
                {"label": "Brown", "min": -30, "max": 10, "color": "#8b6547"},
                {"label": "Dark", "min": -90, "max": -30, "color": "#4a3728"}
            ]
        },
        "glasses": {
            "metric": "confidence",
            "metric_range": [0, 1],
            "unit": "",
            "buckets": [
                {"label": "No", "min": 0, "max": 0.5},
                {"label": "Yes", "min": 0.5, "max": 1}
            ]
        },
        "facial_hair": {
            "metric": "coverage_percentage",
            "metric_range": [0, 100],
            "unit": "%",
            "buckets": [
                {"label": "Clean", "min": 0, "max": 5},
                {"label": "Stubble", "min": 5, "max": 15},
                {"label": "Short", "min": 15, "max": 30},
                {"label": "Medium", "min": 30, "max": 50},
                {"label": "Full", "min": 50, "max": 100}
            ]
        },
        "face_shape": {
            "metric": "length_width_ratio",
            "metric_range": [0.8, 2.0],
            "unit": "",
            "buckets": [
                {"label": "Round", "min": 0.8, "max": 1.35},
                {"label": "Square", "min": 1.35, "max": 1.45},
                {"label": "Oval", "min": 1.45, "max": 1.7},
                {"label": "Oblong", "min": 1.7, "max": 2.0}
            ]
        }
    }
}


@dataclass
class Bucket:
    """A single category bucket with threshold range."""
    label: str
    min: float
    max: float
    color: Optional[str] = None

    def to_dict(self) -> dict:
        result = {"label": self.label, "min": self.min, "max": self.max}
        if self.color:
            result["color"] = self.color
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "Bucket":
        return cls(
            label=data.get("label", "Unknown"),
            min=data.get("min", 0),
            max=data.get("max", 1),
            color=data.get("color")
        )


@dataclass
class AttributeConfig:
    """Configuration for a single attribute with threshold-based buckets."""
    metric: str
    metric_range: List[float]
    unit: str
    buckets: List[Bucket]

    @property
    def count(self) -> int:
        return len(self.buckets)

    @property
    def labels(self) -> List[str]:
        return [b.label for b in self.buckets]

    @property
    def colors(self) -> List[str]:
        return [b.color or "#cccccc" for b in self.buckets]

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "metric_range": self.metric_range,
            "unit": self.unit,
            "buckets": [b.to_dict() for b in self.buckets]
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AttributeConfig":
        buckets = [Bucket.from_dict(b) for b in data.get("buckets", [])]
        return cls(
            metric=data.get("metric", "value"),
            metric_range=data.get("metric_range", [0, 1]),
            unit=data.get("unit", ""),
            buckets=buckets
        )

    def value_to_bucket_index(self, value: float) -> int:
        """Convert a raw metric value to bucket index."""
        for i, bucket in enumerate(self.buckets):
            if bucket.min <= value < bucket.max:
                return i
            # Handle edge case where value equals max of last bucket
            if i == len(self.buckets) - 1 and value == bucket.max:
                return i
        # If outside all ranges, find closest
        if value < self.buckets[0].min:
            return 0
        return len(self.buckets) - 1


@dataclass
class FullAttributeConfig:
    """Complete attribute configuration."""
    version: str
    updated: Optional[str]
    skin_tone: AttributeConfig
    glasses: AttributeConfig
    facial_hair: AttributeConfig
    face_shape: AttributeConfig

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "updated": self.updated,
            "attributes": {
                "skin_tone": self.skin_tone.to_dict(),
                "glasses": self.glasses.to_dict(),
                "facial_hair": self.facial_hair.to_dict(),
                "face_shape": self.face_shape.to_dict()
            }
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FullAttributeConfig":
        attrs = data.get("attributes", {})
        return cls(
            version=data.get("version", "2.0"),
            updated=data.get("updated"),
            skin_tone=AttributeConfig.from_dict(attrs.get("skin_tone", DEFAULT_CONFIG["attributes"]["skin_tone"])),
            glasses=AttributeConfig.from_dict(attrs.get("glasses", DEFAULT_CONFIG["attributes"]["glasses"])),
            facial_hair=AttributeConfig.from_dict(attrs.get("facial_hair", DEFAULT_CONFIG["attributes"]["facial_hair"])),
            face_shape=AttributeConfig.from_dict(attrs.get("face_shape", DEFAULT_CONFIG["attributes"]["face_shape"]))
        )


class ConfigManager:
    """Manages attribute configuration persistence and retrieval."""

    def __init__(self, config_path: Path):
        self.config_path = config_path
        self._config: Optional[FullAttributeConfig] = None
        self._load_config()

    def _load_config(self) -> None:
        """Load configuration from file, or create default if not exists."""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    data = json.load(f)
                # Check version and migrate if needed
                if data.get("version", "1.0") < "2.0":
                    logger.info("Migrating config from v1 to v2")
                    self._config = self._get_default_config()
                    self._save_config()
                else:
                    self._config = FullAttributeConfig.from_dict(data)
                logger.info(f"Loaded attribute config from {self.config_path}")
            except Exception as e:
                logger.warning(f"Failed to load config, using defaults: {e}")
                self._config = self._get_default_config()
                self._save_config()
        else:
            logger.info(f"Config file not found, creating default at {self.config_path}")
            self._config = self._get_default_config()
            self._save_config()

    def _save_config(self) -> None:
        """Save configuration to file."""
        try:
            self._config.updated = datetime.now().isoformat()
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_path, 'w') as f:
                json.dump(self._config.to_dict(), f, indent=2)
            logger.info(f"Saved attribute config to {self.config_path}")
        except Exception as e:
            logger.error(f"Failed to save config: {e}")
            raise

    def _get_default_config(self) -> FullAttributeConfig:
        """Get default configuration."""
        return FullAttributeConfig.from_dict(DEFAULT_CONFIG)

    def get_config(self) -> FullAttributeConfig:
        """Get current configuration."""
        return self._config

    def get_config_dict(self) -> dict:
        """Get current configuration as dictionary."""
        return self._config.to_dict()

    def update_config(self, new_config: dict) -> FullAttributeConfig:
        """Update configuration from dictionary."""
        self._validate_config(new_config)
        self._config = FullAttributeConfig.from_dict(new_config)
        self._save_config()
        return self._config

    def reset_to_defaults(self) -> FullAttributeConfig:
        """Reset configuration to defaults."""
        self._config = self._get_default_config()
        self._save_config()
        return self._config

    def _validate_config(self, config: dict) -> None:
        """Validate full configuration."""
        attrs = config.get("attributes", {})
        for attr_name in ["skin_tone", "glasses", "facial_hair", "face_shape"]:
            if attr_name not in attrs:
                raise ValueError(f"Missing attribute: {attr_name}")
            self._validate_attribute_config(attr_name, attrs[attr_name])

    def _validate_attribute_config(self, attr_name: str, config: dict) -> None:
        """Validate a single attribute configuration."""
        buckets = config.get("buckets", [])
        metric_range = config.get("metric_range", [0, 1])

        if len(buckets) < 1:
            raise ValueError(f"{attr_name}: must have at least 1 bucket")

        # Validate each bucket has required fields
        for i, bucket in enumerate(buckets):
            if "label" not in bucket:
                raise ValueError(f"{attr_name}: bucket {i} missing label")
            if "min" not in bucket or "max" not in bucket:
                raise ValueError(f"{attr_name}: bucket {i} missing min/max")
            if bucket["min"] >= bucket["max"]:
                raise ValueError(f"{attr_name}: bucket {i} min must be less than max")

        # Sort buckets by min value for overlap/gap checking
        sorted_buckets = sorted(buckets, key=lambda b: b["min"])

        # Check for overlaps and gaps between adjacent buckets
        for i in range(len(sorted_buckets) - 1):
            current = sorted_buckets[i]
            next_bucket = sorted_buckets[i + 1]

            # Check for overlap
            if current["max"] > next_bucket["min"]:
                raise ValueError(
                    f"{attr_name}: overlap between '{current['label']}' (max: {current['max']}) "
                    f"and '{next_bucket['label']}' (min: {next_bucket['min']})"
                )

            # Check for gap
            if current["max"] < next_bucket["min"]:
                raise ValueError(
                    f"{attr_name}: gap between '{current['label']}' (max: {current['max']}) "
                    f"and '{next_bucket['label']}' (min: {next_bucket['min']}). Buckets must be contiguous."
                )

        # Check that buckets cover the full metric range
        if len(sorted_buckets) > 0:
            range_min, range_max = metric_range
            first_bucket = sorted_buckets[0]
            last_bucket = sorted_buckets[-1]

            if first_bucket["min"] > range_min:
                raise ValueError(
                    f"{attr_name}: first bucket '{first_bucket['label']}' starts at {first_bucket['min']}, "
                    f"but metric range starts at {range_min}. No gap allowed at start."
                )

            if last_bucket["max"] < range_max:
                raise ValueError(
                    f"{attr_name}: last bucket '{last_bucket['label']}' ends at {last_bucket['max']}, "
                    f"but metric range ends at {range_max}. No gap allowed at end."
                )

    # Helper methods for attribute ranges
    def get_skin_tone_range(self) -> tuple:
        """Get skin tone bucket index range (0 to count-1)."""
        return (0, self._config.skin_tone.count - 1)

    def get_glasses_range(self) -> tuple:
        """Get glasses bucket index range (0 to count-1)."""
        return (0, self._config.glasses.count - 1)

    def get_facial_hair_range(self) -> tuple:
        """Get facial hair bucket index range (0 to count-1)."""
        return (0, self._config.facial_hair.count - 1)

    def get_face_shape_range(self) -> tuple:
        """Get face shape bucket index range (0 to count-1)."""
        return (0, self._config.face_shape.count - 1)

    def get_skin_tone_label(self, index: int) -> str:
        """Get skin tone label for index."""
        if 0 <= index < self._config.skin_tone.count:
            return self._config.skin_tone.labels[index]
        return f"Skin Tone {index}"

    def get_glasses_label(self, index: int) -> str:
        """Get glasses label for index."""
        if 0 <= index < self._config.glasses.count:
            return self._config.glasses.labels[index]
        return "Yes" if index else "No"

    def get_facial_hair_label(self, index: int) -> str:
        """Get facial hair label for index."""
        if 0 <= index < self._config.facial_hair.count:
            return self._config.facial_hair.labels[index]
        return f"Facial Hair {index}"

    def get_face_shape_label(self, index: int) -> str:
        """Get face shape label for index."""
        if 0 <= index < self._config.face_shape.count:
            return self._config.face_shape.labels[index]
        return f"Face Shape {index}"

    # Value-to-index conversion methods
    def ita_to_bucket_index(self, ita_angle: float) -> int:
        """Convert ITA angle to skin tone bucket index."""
        return self._config.skin_tone.value_to_bucket_index(ita_angle)

    def glasses_confidence_to_bucket_index(self, confidence: float) -> int:
        """Convert glasses confidence to bucket index."""
        return self._config.glasses.value_to_bucket_index(confidence)

    def coverage_to_bucket_index(self, coverage: float) -> int:
        """Convert facial hair coverage to bucket index."""
        return self._config.facial_hair.value_to_bucket_index(coverage)

    def ratio_to_bucket_index(self, ratio: float) -> int:
        """Convert face shape ratio to bucket index."""
        return self._config.face_shape.value_to_bucket_index(ratio)


# Singleton instance
_config_manager: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    """Get the singleton ConfigManager instance."""
    global _config_manager
    if _config_manager is None:
        from .config import DATA_DIR
        config_path = DATA_DIR / "attribute_config.json"
        _config_manager = ConfigManager(config_path)
    return _config_manager


def reset_config_manager() -> None:
    """Reset the singleton (useful for testing)."""
    global _config_manager
    _config_manager = None
