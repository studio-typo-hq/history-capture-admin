#!/usr/bin/env python3
"""
Migrate existing target images to the new group-based database structure.

This script:
1. Copies target images from the old location to the new unified structure
2. Creates groups based on themes
3. Adds images as either group defaults or variations

Run from the face-swap-unified directory:
    python scripts/migrate_targets.py
"""

import sys
import shutil
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.matching.target_database import (
    TargetDatabase, VariationKey, get_database
)
from app.config import TARGETS_IMAGES_DIR, DATA_DIR

# Source directory (old location)
OLD_TARGETS_DIR = Path(__file__).parent.parent.parent / "target"

# Target entries with manually specified attributes
# These are based on visual inspection of the images
# Now grouped by theme - first entry in each theme becomes the default
TARGET_DEFINITIONS = [
    # Postal Worker group
    {
        "filename": "image (1).png",
        "theme": "postal_worker",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 4,
            "facial_hair": "full",
            "face_shape": "oval",
        },
    },
    # Portrait group
    {
        "filename": "image (2).png",
        "theme": "portrait",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 3,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
    {
        "filename": "image (3).png",
        "theme": "portrait",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 3,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
    {
        "filename": "image (4).png",
        "theme": "portrait",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 3,
            "facial_hair": "clean",
            "face_shape": "round",
        },
    },
    {
        "filename": "image (5).png",
        "theme": "portrait",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 3,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
    # Radio Operator group - has skin tone variations!
    {
        "filename": "radio.png",
        "theme": "radio_operator",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 3,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
    {
        "filename": "telephone_dark.png",
        "theme": "radio_operator",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 8,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
    # Telephone Operator group
    {
        "filename": "telephonewoman.jpg",
        "theme": "telephone_operator",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 3,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
    # Weavy group
    {
        "filename": "weavy-Gemini 3 (Nano Banana Pro)-2026-01-08 at 14.44.41.png",
        "theme": "weavy",
        "attributes": {
            "glasses": False,
            "skin_tone_monk": 4,
            "facial_hair": "clean",
            "face_shape": "oval",
        },
    },
]


def migrate_targets():
    """Migrate all target images to the new group structure."""
    print("=" * 60)
    print("Target Image Migration Script (Group-based)")
    print("=" * 60)

    # Ensure images directory exists
    TARGETS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nTarget images directory: {TARGETS_IMAGES_DIR}")

    # Get database
    db = get_database()
    print(f"Database path: {db.db_path}")

    # Check source directory
    if not OLD_TARGETS_DIR.exists():
        print(f"\nERROR: Source directory not found: {OLD_TARGETS_DIR}")
        print("Make sure the 'target' folder exists in the project root.")
        return

    print(f"\nSource directory: {OLD_TARGETS_DIR}")

    # Group targets by theme
    by_theme = {}
    for target_def in TARGET_DEFINITIONS:
        theme = target_def["theme"]
        if theme not in by_theme:
            by_theme[theme] = []
        by_theme[theme].append(target_def)

    print(f"\nFound {len(by_theme)} themes: {list(by_theme.keys())}")

    # Process each theme as a group
    groups_created = 0
    variations_added = 0
    files_copied = 0

    for theme, targets in by_theme.items():
        print(f"\n--- Theme: {theme} ({len(targets)} images) ---")

        # First target becomes the default
        default_target = targets[0]
        default_filename = default_target["filename"]
        source_path = OLD_TARGETS_DIR / default_filename

        if not source_path.exists():
            print(f"  SKIP: Default file not found: {default_filename}")
            continue

        # Copy image to new location
        dest_path = TARGETS_IMAGES_DIR / default_filename
        if not dest_path.exists():
            shutil.copy2(source_path, dest_path)
            print(f"  Copied default: {default_filename}")
            files_copied += 1
        else:
            print(f"  Default exists: {default_filename}")

        # Create group with default image
        group = db.add_group(
            name=theme.replace("_", " ").title(),
            default_image=default_filename,
            default_path=f"images/{default_filename}"
        )
        groups_created += 1
        print(f"  Created group: {group.id} ({group.name})")

        # Add all images as variations (including default, for exact matching)
        for target_def in targets:
            filename = target_def["filename"]
            attrs = target_def["attributes"]

            # Copy file if needed
            source_path = OLD_TARGETS_DIR / filename
            if not source_path.exists():
                print(f"    SKIP: File not found: {filename}")
                continue

            dest_path = TARGETS_IMAGES_DIR / filename
            if not dest_path.exists():
                shutil.copy2(source_path, dest_path)
                files_copied += 1

            # Create variation key
            key = VariationKey(
                skin_tone_monk=attrs["skin_tone_monk"],
                glasses=attrs["glasses"],
                facial_hair=attrs["facial_hair"],
                face_shape=attrs["face_shape"],
            )

            # Add variation
            variation = db.add_variation(
                group_id=group.id,
                filename=filename,
                path=f"images/{filename}",
                key=key
            )

            if variation:
                variations_added += 1
                print(f"    Added variation: {filename}")
                print(f"      Key: ST{attrs['skin_tone_monk']}, "
                      f"G={attrs['glasses']}, "
                      f"FH={attrs['facial_hair']}, "
                      f"FS={attrs['face_shape']}")

    # Summary
    print("\n" + "=" * 60)
    print("Migration Complete")
    print("=" * 60)
    print(f"  Groups created: {groups_created}")
    print(f"  Variations added: {variations_added}")
    print(f"  Files copied: {files_copied}")
    print(f"\nDatabase saved to: {db.db_path}")

    # Show stats
    stats = db.get_stats()
    print("\nDatabase Statistics:")
    print(f"  Total groups: {stats['total_groups']}")
    print(f"  Total variations: {stats['total_variations']}")
    print(f"  By skin tone: {stats['by_skin_tone']}")

    print("\nGroups:")
    for g in stats['groups']:
        print(f"  - {g['name']}: {g['variation_count']} variations")


if __name__ == "__main__":
    migrate_targets()
