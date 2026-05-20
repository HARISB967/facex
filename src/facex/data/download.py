"""
FaceX — Dataset Download & Organization

Downloads the FER-2013 dataset from Kaggle using kagglehub and
organizes it into the project's data/ directory structure.

The msambare/fer2013 dataset comes pre-organized as:
    train/
        Angry/, Disgust/, Fear/, Happy/, Sad/, Surprise/, Neutral/
    test/
        Angry/, Disgust/, Fear/, Happy/, Sad/, Surprise/, Neutral/

Each subdirectory contains 48x48 grayscale face images in .jpg format.
"""

import os
import shutil
from pathlib import Path

import kagglehub


DATASET_HANDLE = "msambare/fer2013"

# Project root is 3 levels up from this file: src/facex/data/download.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_fer2013(force: bool = False) -> Path:
    """
    Download FER-2013 dataset and copy it into data/raw/.

    Args:
        force: If True, re-download even if already cached.

    Returns:
        Path to the raw data directory.
    """
    print("=" * 50)
    print("  FaceX -- Downloading FER-2013 Dataset")
    print("=" * 50)

    # Step 1: Download via kagglehub (handles caching)
    print(f"\n[1/2] Downloading from Kaggle: {DATASET_HANDLE}")
    cache_path = Path(kagglehub.dataset_download(DATASET_HANDLE, force_download=force))
    print(f"      Cached at: {cache_path}")

    # Step 2: Copy into project's data/raw/ directory
    target_dir = RAW_DATA_DIR / "fer2013"
    print(f"\n[2/2] Organizing into: {target_dir}")

    if target_dir.exists() and not force:
        print("      Dataset already exists in data/raw/. Skipping copy.")
        print("      (Use --force to re-download)")
    else:
        if target_dir.exists():
            shutil.rmtree(target_dir)

        shutil.copytree(cache_path, target_dir)
        print("      Copy complete.")

    # Print dataset summary
    _print_summary(target_dir)

    return target_dir


def _print_summary(dataset_dir: Path) -> None:
    """Print a summary of the downloaded dataset structure."""
    print(f"\n{'=' * 50}")
    print("  Dataset Summary")
    print(f"{'=' * 50}")

    for split in ["train", "test"]:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            print(f"\n  [{split.upper()}] -- not found")
            continue

        total = 0
        print(f"\n  [{split.upper()}]")
        for emotion_dir in sorted(split_dir.iterdir()):
            if emotion_dir.is_dir():
                count = len(list(emotion_dir.glob("*.jpg"))) + len(list(emotion_dir.glob("*.png")))
                total += count
                print(f"    {emotion_dir.name:12s} : {count:5d} images")
        print(f"    {'TOTAL':12s} : {total:5d} images")

    print(f"\n{'=' * 50}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download FER-2013 dataset")
    parser.add_argument("--force", action="store_true", help="Force re-download")
    args = parser.parse_args()

    download_fer2013(force=args.force)
