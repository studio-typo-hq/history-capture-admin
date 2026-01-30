#!/usr/bin/env python3
"""
Script to download the pre-trained facial attributes model from Google Drive.
"""
import os
import sys

def download_model():
    """Download the facial attributes model from Google Drive."""
    try:
        import gdown
    except ImportError:
        print("Error: gdown not installed. Run: pip install gdown")
        sys.exit(1)

    # Model directory - go up one level from scripts/ to project root
    project_root = os.path.dirname(os.path.dirname(__file__))
    model_dir = os.path.join(project_root, "models", "facial_attributes")
    os.makedirs(model_dir, exist_ok=True)

    # Google Drive folder ID containing the model
    # Source: https://github.com/dsabarinathan/Facial-Attribute-Recognition-from-face-images
    folder_id = "1NWz2E3b75mO_Ox8tb9d77vBi8dNHUv1T"

    print("=" * 60)
    print("Facial Attributes Model Downloader")
    print("=" * 60)
    print(f"\nSource: FacialAttributesExtractor (MIT License)")
    print(f"GitHub: https://github.com/dsabarinathan/Facial-Attribute-Recognition-from-face-images")
    print(f"\nDownload destination: {model_dir}")
    print("-" * 60)

    # Download the folder contents
    print("\nDownloading model files from Google Drive...")
    print("This may take a few minutes depending on your connection.\n")

    try:
        # Download entire folder
        url = f"https://drive.google.com/drive/folders/{folder_id}"
        gdown.download_folder(url, output=model_dir, quiet=False)

        print("\n" + "=" * 60)
        print("Download complete!")
        print("=" * 60)

        # List downloaded files
        print("\nDownloaded files:")
        for root, dirs, files in os.walk(model_dir):
            for file in files:
                filepath = os.path.join(root, file)
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"  - {file} ({size_mb:.2f} MB)")

        print("\nYou can now run the application with: python app.py")

    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("\nManual download instructions:")
        print(f"1. Visit: https://drive.google.com/drive/folders/{folder_id}")
        print(f"2. Download the model files")
        print(f"3. Place them in: {model_dir}")
        sys.exit(1)


if __name__ == "__main__":
    download_model()
