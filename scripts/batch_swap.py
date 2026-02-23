#!/usr/bin/env python3
"""
Batch Face Swap Script

Swaps faces from a folder of source images onto target image(s),
applies sharpening, and saves the results.

Run from face-swap-unified directory:
    python scripts/batch_swap.py --faces data/test_faces --target data/targets/6/default.png
    python scripts/batch_swap.py -f faces/ -t data/targets/images/ -o output/ -s 2.0
    python scripts/batch_swap.py -f faces/ -t target.jpg -m inswapper
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sharpen_image(image: np.ndarray, strength: float) -> np.ndarray:
    """Apply unsharp mask sharpening to an image."""
    sigma = 3.0
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def collect_images(path: Path) -> list[Path]:
    """Collect all image files from a path (file or directory)."""
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [path]
        return []

    if path.is_dir():
        images = sorted(
            f for f in path.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        return images

    return []


def main():
    parser = argparse.ArgumentParser(
        description="Batch face swap with sharpening",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/batch_swap.py -f faces/ -t target.jpg
  python scripts/batch_swap.py -f faces/ -t data/targets/images/ -o output/
  python scripts/batch_swap.py -f faces/ -t target.jpg -s 3.0
  python scripts/batch_swap.py -f faces/ -t target.jpg -s 0   # no sharpening
  python scripts/batch_swap.py -f faces/ -t target.jpg -m inswapper
        """,
    )
    parser.add_argument(
        "--faces", "-f", type=Path, required=True,
        help="Folder of source face images (or single image)",
    )
    parser.add_argument(
        "--target", "-t", type=Path, required=True,
        help="Target image or folder of target images",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("output"),
        help="Output folder (default: output/)",
    )
    parser.add_argument(
        "--sharpen", "-s", type=float, default=2.0,
        help="Sharpening strength (default: 2.0, 0=off)",
    )
    parser.add_argument(
        "--model", "-m", choices=["inswapper", "hyperswap"], default=None,
        help="Swap model to use (default: from SWAP_MODEL env var or 'hyperswap')",
    )
    args = parser.parse_args()

    # Set SWAP_MODEL env var before importing app modules
    if args.model:
        os.environ["SWAP_MODEL"] = args.model

    # Import app modules after env var is set
    from app.swap.faceswap import get_face_swapper
    from app.core.model_manager import get_model_manager
    from app.config import SWAP_MODEL

    # Validate inputs
    if not args.faces.exists():
        print(f"Error: faces path not found: {args.faces}")
        sys.exit(1)
    if not args.target.exists():
        print(f"Error: target path not found: {args.target}")
        sys.exit(1)

    face_images = collect_images(args.faces)
    target_images = collect_images(args.target)

    if not face_images:
        print(f"Error: no images found in {args.faces}")
        sys.exit(1)
    if not target_images:
        print(f"Error: no images found in {args.target}")
        sys.exit(1)

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Batch Face Swap")
    print("=" * 60)
    print(f"  Model:      {SWAP_MODEL}")
    print(f"  Faces:      {len(face_images)} image(s) from {args.faces}")
    print(f"  Targets:    {len(target_images)} image(s) from {args.target}")
    print(f"  Output:     {args.output}")
    print(f"  Sharpen:    {args.sharpen if args.sharpen > 0 else 'off'}")
    print(f"  Total jobs: {len(face_images) * len(target_images)}")
    print("=" * 60)

    # Load models
    print("\nLoading models...")
    t0 = time.time()
    model_manager = get_model_manager()
    model_manager.load_models()
    print(f"Models loaded in {time.time() - t0:.1f}s\n")

    swapper = get_face_swapper()

    success_count = 0
    fail_count = 0
    total = len(face_images) * len(target_images)
    job = 0
    total_start = time.time()

    for face_path in face_images:
        source_img = cv2.imread(str(face_path))
        if source_img is None:
            print(f"  SKIP: Could not read {face_path.name}")
            fail_count += len(target_images)
            job += len(target_images)
            continue

        for target_path in target_images:
            job += 1
            target_img = cv2.imread(str(target_path))
            if target_img is None:
                print(f"  SKIP: Could not read {target_path.name}")
                fail_count += 1
                continue

            out_name = f"{face_path.stem}_x_{target_path.stem}.png"
            out_path = args.output / out_name

            print(f"[{job}/{total}] {face_path.name} -> {target_path.name} ... ", end="", flush=True)
            t1 = time.time()

            try:
                result = swapper.swap(source_img, target_img)

                if not result.success:
                    print(f"FAIL: {result.error_message}")
                    fail_count += 1
                    continue

                output_img = result.result_image

                if args.sharpen > 0:
                    output_img = sharpen_image(output_img, args.sharpen)

                cv2.imwrite(str(out_path), output_img)
                elapsed = time.time() - t1

                h, w = output_img.shape[:2]
                faces_info = f"faces: {result.source_faces_count}→{result.target_faces_count}"
                print(f"OK ({w}x{h}, {faces_info}, {elapsed:.1f}s) -> {out_name}")
                success_count += 1
            except Exception as e:
                print(f"ERROR: {e}")
                fail_count += 1

    # Summary
    print("\n" + "=" * 60)
    print("  Done!")
    print("=" * 60)
    total_elapsed = time.time() - total_start
    print(f"  Model:   {SWAP_MODEL}")
    print(f"  Success: {success_count}")
    print(f"  Failed:  {fail_count}")
    print(f"  Time:    {total_elapsed:.1f}s")
    print(f"  Output:  {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
