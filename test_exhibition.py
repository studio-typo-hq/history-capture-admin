#!/usr/bin/env python3
"""
Test script for the Exhibition Controller.

Simulates a button press by:
1. Sending UDP "start" message to the exhibition controller
2. After a short delay (simulating camera), copies a test image as picture.png

Usage:
  python test_exhibition.py                          # uses default test image
  python test_exhibition.py --image /path/to/face.jpg
  python test_exhibition.py --port 12345 --delay 4
"""

import os
import sys
import time
import socket
import shutil
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Test Exhibition Controller")
    parser.add_argument("--image", type=str,
                        default="/Users/rajbeer1/Desktop/proj/history/faces/Manu.jpg",
                        help="Path to test face image")
    parser.add_argument("--port", type=int, default=12345,
                        help="UDP port to send to (default: 12345)")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Host to send UDP to (default: 127.0.0.1)")
    parser.add_argument("--media", type=str, default="./media",
                        help="Media folder where picture.png goes")
    parser.add_argument("--delay", type=float, default=4.0,
                        help="Delay before placing image (simulates camera, default: 4s)")
    parser.add_argument("--udp-only", action="store_true",
                        help="Only send UDP, don't copy image")

    args = parser.parse_args()

    # Validate image exists
    if not args.udp_only and not os.path.isfile(args.image):
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    media_folder = Path(args.media)
    media_folder.mkdir(parents=True, exist_ok=True)

    # Step 1: Send UDP "start"
    print(f"Sending UDP 'start' to {args.host}:{args.port}...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.sendto(b"start", (args.host, args.port))
    sock.close()
    print("UDP 'start' sent!")

    if args.udp_only:
        print("Done (UDP only mode).")
        return

    # Step 2: Wait (simulating camera delay)
    print(f"Waiting {args.delay}s (simulating camera capture)...")
    time.sleep(args.delay)

    # Step 3: Copy test image as picture.png
    dest = media_folder / "picture.png"
    shutil.copy2(args.image, str(dest))
    print(f"Copied {args.image} -> {dest}")
    print("Done! Exhibition controller should now process the image.")


if __name__ == "__main__":
    main()
