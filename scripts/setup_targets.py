#!/usr/bin/env python3
"""
Setup 9 target folders with default images.

Creates folders 1, 2, 3, 4, 5, 6, 7, 8, 9 under data/targets/
and copies existing images as defaults.

Run from face-swap-unified directory:
    python scripts/setup_targets.py
"""

import sys
import shutil
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.matching.target_database import get_database, reset_database, TARGETS_DIR

# Source images directory
IMAGES_DIR = TARGETS_DIR / "images"

# 9 targets with their source images and names
TARGETS = [
    {"folder": "1", "name": "Postal Worker", "image": "image (1).png"},
    {"folder": "2", "name": "Portrait Classic", "image": "image (2).png"},
    {"folder": "3", "name": "Portrait Modern", "image": "image (3).png"},
    {"folder": "4", "name": "Portrait Round", "image": "image (4).png"},
    {"folder": "5", "name": "Portrait Simple", "image": "image (5).png"},
    {"folder": "6", "name": "Radio Operator", "image": "radio.png"},
    {"folder": "7", "name": "Radio Dark", "image": "telephone_dark.png"},
    {"folder": "8", "name": "Telephone Woman", "image": "telephonewoman.jpg"},
    {"folder": "9", "name": "Weavy", "image": "weavy-Gemini 3 (Nano Banana Pro)-2026-01-08 at 14.44.41.png"},
]


def setup_targets():
    print("=" * 60)
    print("Setting up 9 target folders")
    print("=" * 60)

    # Reset database singleton to get fresh instance
    reset_database()
    db = get_database()

    print(f"\nTargets directory: {TARGETS_DIR}")
    print(f"Source images: {IMAGES_DIR}")

    created = 0
    skipped = 0

    for target_def in TARGETS:
        folder = target_def["folder"]
        name = target_def["name"]
        source_image = target_def["image"]

        folder_path = TARGETS_DIR / folder
        source_path = IMAGES_DIR / source_image

        print(f"\n--- Target {folder}: {name} ---")

        # Check source exists
        if not source_path.exists():
            print(f"  SKIP: Source image not found: {source_image}")
            skipped += 1
            continue

        # Create folder
        folder_path.mkdir(parents=True, exist_ok=True)

        # Copy image as default.ext
        ext = source_path.suffix
        default_name = f"default{ext}"
        dest_path = folder_path / default_name

        if not dest_path.exists():
            shutil.copy2(source_path, dest_path)
            print(f"  Copied: {source_image} -> {folder}/{default_name}")
        else:
            print(f"  Exists: {default_name}")

        # Add to database
        target = db.add_target(
            name=name,
            folder=folder,
            default_image=default_name
        )
        created += 1
        print(f"  Created target: {target.id}")

    # Summary
    print("\n" + "=" * 60)
    print("Setup Complete")
    print("=" * 60)
    print(f"  Created: {created}")
    print(f"  Skipped: {skipped}")
    print(f"\nDatabase: {db.db_path}")

    # Show final state
    print("\nTargets in database:")
    for t in db.get_all_targets():
        print(f"  [{t.id}] {t.name} -> {t.folder}/")


if __name__ == "__main__":
    setup_targets()
