"""
Target database with folder-based structure.

Each of the 9 targets has:
- Its own folder containing all its images
- A main/default image
- Variations keyed by parameter combinations (all numeric for matrix view)

Parameters (all numeric):
- skin_tone: 1-10 (Monk scale)
- glasses: 0 or 1 (no/yes)
- facial_hair: 0-4 (clean=0, stubble=1, mustache=2, goatee=3, full=4)
- face_shape: 0-4 (oval=0, round=1, square=2, oblong=3, heart=4)
"""

import json
import logging
import uuid
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from ..config import DATA_DIR

logger = logging.getLogger(__name__)

# Base directory for targets
TARGETS_DIR = DATA_DIR / "targets"

# Parameter labels for display
FACIAL_HAIR_LABELS = {0: "Clean", 1: "Stubble", 2: "Mustache", 3: "Goatee", 4: "Full Beard"}
FACE_SHAPE_LABELS = {0: "Oval", 1: "Round", 2: "Square", 3: "Oblong", 4: "Heart"}


@dataclass
class VariationKey:
    """
    Key identifying a specific parameter combination.
    All values are numeric for easy matrix display.
    """
    skin_tone: int  # 1-10
    glasses: int  # 0 or 1
    facial_hair: int  # 0-4
    face_shape: int  # 0-4

    def to_key_string(self) -> str:
        """Generate unique string key for this combination."""
        return f"st{self.skin_tone}_g{self.glasses}_fh{self.facial_hair}_fs{self.face_shape}"

    def to_dict(self) -> dict:
        return {
            "skin_tone": self.skin_tone,
            "glasses": self.glasses,
            "facial_hair": self.facial_hair,
            "face_shape": self.face_shape,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VariationKey":
        return cls(
            skin_tone=data["skin_tone"],
            glasses=data["glasses"],
            facial_hair=data["facial_hair"],
            face_shape=data["face_shape"],
        )


@dataclass
class Variation:
    """A specific image for a parameter combination."""
    id: str
    filename: str
    key: VariationKey
    added_date: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "key": self.key.to_dict(),
            "added_date": self.added_date,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Variation":
        return cls(
            id=data["id"],
            filename=data["filename"],
            key=VariationKey.from_dict(data["key"]),
            added_date=data.get("added_date", datetime.now().isoformat()),
        )


@dataclass
class Target:
    """
    A single target with its own folder and variations.
    """
    id: str
    name: str
    folder: str  # Folder name under data/targets/
    default_image: str  # Main image filename
    variations: Dict[str, Variation] = field(default_factory=dict)
    created_date: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def folder_path(self) -> Path:
        """Get full path to target's folder."""
        return TARGETS_DIR / self.folder

    @property
    def default_path(self) -> str:
        """Get relative path to default image."""
        return f"{self.folder}/{self.default_image}"

    def get_variation(self, key: VariationKey) -> Optional[Variation]:
        """Get variation for exact key match."""
        key_str = key.to_key_string()
        return self.variations.get(key_str)

    def add_variation(self, filename: str, key: VariationKey) -> Variation:
        """Add or update a variation."""
        key_str = key.to_key_string()
        variation = Variation(
            id=uuid.uuid4().hex[:8],
            filename=filename,
            key=key,
        )
        self.variations[key_str] = variation
        return variation

    def remove_variation(self, key: VariationKey) -> Optional[Variation]:
        """Remove a variation by key. Returns removed variation or None."""
        key_str = key.to_key_string()
        return self.variations.pop(key_str, None)

    def get_best_match(self, key: VariationKey) -> Tuple[str, str, bool]:
        """
        Get best matching image for key.
        Returns (filename, path, is_exact_match)
        """
        variation = self.get_variation(key)
        if variation:
            return variation.filename, f"{self.folder}/{variation.filename}", True
        return self.default_image, self.default_path, False

    def get_variations_list(self) -> List[Dict]:
        """Get flat list of all variations for display."""
        return [
            {
                "id": v.id,
                "filename": v.filename,
                "path": f"{self.folder}/{v.filename}",
                "skin_tone": v.key.skin_tone,
                "glasses": v.key.glasses,
                "facial_hair": v.key.facial_hair,
                "face_shape": v.key.face_shape,
                "facial_hair_label": FACIAL_HAIR_LABELS.get(v.key.facial_hair, "Unknown"),
                "face_shape_label": FACE_SHAPE_LABELS.get(v.key.face_shape, "Unknown"),
            }
            for v in self.variations.values()
        ]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "folder": self.folder,
            "default_image": self.default_image,
            "variations": {k: v.to_dict() for k, v in self.variations.items()},
            "created_date": self.created_date,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Target":
        target = cls(
            id=data["id"],
            name=data["name"],
            folder=data["folder"],
            default_image=data["default_image"],
            created_date=data.get("created_date", datetime.now().isoformat()),
        )
        for key_str, var_data in data.get("variations", {}).items():
            target.variations[key_str] = Variation.from_dict(var_data)
        return target


class TargetDatabase:
    """
    Database for the 9 targets and their variations.
    Each target has its own folder.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.db_path = TARGETS_DIR / "database.json"
        self.targets: Dict[str, Target] = {}

        # Ensure directory exists
        TARGETS_DIR.mkdir(parents=True, exist_ok=True)

        self._load()
        self._initialized = True
        logger.info(f"TargetDatabase initialized with {len(self.targets)} targets")

    def _load(self):
        """Load database from JSON file."""
        if not self.db_path.exists():
            logger.info("No database found, starting fresh")
            return

        try:
            with open(self.db_path, 'r') as f:
                data = json.load(f)

            version = data.get("version", "1.0")

            if version == "3.0":
                for target_data in data.get("targets", []):
                    target = Target.from_dict(target_data)
                    self.targets[target.id] = target
                logger.info(f"Loaded {len(self.targets)} targets from database v3.0")
            else:
                logger.info(f"Old database version {version}, starting fresh")
                self.targets = {}

        except Exception as e:
            logger.error(f"Failed to load database: {e}")
            self.targets = {}

    def _save(self):
        """Save database to JSON file."""
        try:
            data = {
                "version": "3.0",
                "updated": datetime.now().isoformat(),
                "targets": [t.to_dict() for t in self.targets.values()],
            }

            with open(self.db_path, 'w') as f:
                json.dump(data, f, indent=2)

            logger.debug(f"Saved {len(self.targets)} targets to database")

        except Exception as e:
            logger.error(f"Failed to save database: {e}")

    def get_target(self, target_id: str) -> Optional[Target]:
        """Get a target by ID."""
        return self.targets.get(target_id)

    def get_all_targets(self) -> List[Target]:
        """Get all targets."""
        return list(self.targets.values())

    def add_target(self, name: str, folder: str, default_image: str) -> Target:
        """Add a new target with its own folder."""
        target_id = uuid.uuid4().hex[:8]

        # Create folder
        folder_path = TARGETS_DIR / folder
        folder_path.mkdir(parents=True, exist_ok=True)

        target = Target(
            id=target_id,
            name=name,
            folder=folder,
            default_image=default_image,
        )

        self.targets[target_id] = target
        self._save()

        logger.info(f"Added target: {name} ({target_id}) in folder {folder}")
        return target

    def update_target(self, target_id: str, name: str = None, default_image: str = None) -> Optional[Target]:
        """Update a target's info."""
        target = self.targets.get(target_id)
        if not target:
            return None

        if name is not None:
            target.name = name
        if default_image is not None:
            target.default_image = default_image

        self._save()
        return target

    def delete_target(self, target_id: str, delete_folder: bool = False) -> bool:
        """Delete a target."""
        target = self.targets.get(target_id)
        if not target:
            return False

        if delete_folder:
            folder_path = target.folder_path
            if folder_path.exists():
                shutil.rmtree(folder_path)
                logger.info(f"Deleted folder: {folder_path}")

        del self.targets[target_id]
        self._save()
        return True

    def add_variation(
        self,
        target_id: str,
        filename: str,
        key: VariationKey,
        image_data: bytes = None
    ) -> Optional[Variation]:
        """
        Add a variation to a target.
        If image_data provided, saves to target's folder.
        """
        target = self.targets.get(target_id)
        if not target:
            return None

        # Save image if provided
        if image_data:
            image_path = target.folder_path / filename
            target.folder_path.mkdir(parents=True, exist_ok=True)
            with open(image_path, 'wb') as f:
                f.write(image_data)
            logger.info(f"Saved variation image: {image_path}")

        variation = target.add_variation(filename, key)
        self._save()

        logger.info(f"Added variation to {target.name}: {key.to_key_string()}")
        return variation

    def remove_variation(
        self,
        target_id: str,
        key: VariationKey,
        delete_file: bool = False
    ) -> bool:
        """Remove a variation from a target."""
        target = self.targets.get(target_id)
        if not target:
            return False

        variation = target.remove_variation(key)

        if variation:
            if delete_file:
                file_path = target.folder_path / variation.filename
                if file_path.exists():
                    file_path.unlink()
                    logger.info(f"Deleted file: {file_path}")

            self._save()
            return True
        return False

    def get_stats(self) -> dict:
        """Get database statistics."""
        total_variations = sum(len(t.variations) for t in self.targets.values())

        by_skin_tone = {}
        for t in self.targets.values():
            for v in t.variations.values():
                st = str(v.key.skin_tone)
                by_skin_tone[st] = by_skin_tone.get(st, 0) + 1

        return {
            "total_targets": len(self.targets),
            "total_variations": total_variations,
            "by_skin_tone": by_skin_tone,
            "targets": [
                {
                    "id": t.id,
                    "name": t.name,
                    "folder": t.folder,
                    "variation_count": len(t.variations),
                }
                for t in self.targets.values()
            ],
        }


# Singleton accessor
_database: Optional[TargetDatabase] = None


def get_database() -> TargetDatabase:
    """Get the singleton database instance."""
    global _database
    if _database is None:
        _database = TargetDatabase()
    return _database


def reset_database():
    """Reset singleton (for testing)."""
    global _database
    _database = None
    TargetDatabase._instance = None


# ==================== Legacy Compatibility ====================

@dataclass
class TargetAttributes:
    """Legacy: Attributes for matching."""
    glasses: bool
    skin_tone_monk: int
    facial_hair: str
    face_shape: str

    def to_variation_key(self) -> VariationKey:
        """Convert to numeric VariationKey."""
        fh_map = {"clean": 0, "stubble": 1, "mustache": 2, "goatee": 3, "full": 4}
        fs_map = {"oval": 0, "round": 1, "square": 2, "oblong": 3, "heart": 4}

        return VariationKey(
            skin_tone=self.skin_tone_monk,
            glasses=1 if self.glasses else 0,
            facial_hair=fh_map.get(self.facial_hair, 0),
            face_shape=fs_map.get(self.face_shape, 0),
        )

    def to_dict(self) -> dict:
        return asdict(self)
