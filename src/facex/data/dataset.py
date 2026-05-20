"""
FaceX — PyTorch Dataset & DataLoader

Provides a custom PyTorch Dataset for the FER-2013 images and
factory functions to create train/validation/test DataLoaders
with proper preprocessing and augmentation.

The FER-2013 (msambare version) layout:
    data/raw/fer2013/
        train/
            Angry/, Disgust/, Fear/, Happy/, Sad/, Surprise/, Neutral/
        test/
            Angry/, Disgust/, Fear/, Happy/, Sad/, Surprise/, Neutral/
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image


# Emotion classes in canonical order (matches FER-2013 label indices)
EMOTION_CLASSES = [
    "Angry",     # 0
    "Disgust",   # 1
    "Fear",      # 2
    "Happy",     # 3
    "Sad",       # 4
    "Surprise",  # 5
    "Neutral",   # 6
]

NUM_CLASSES = len(EMOTION_CLASSES)

# --- Normalization stats (computed from FER-2013 training set) ---
# FER-2013 images are grayscale, so single-channel mean/std
FER2013_MEAN = [0.5077]
FER2013_STD = [0.2534]


class FER2013Dataset(Dataset):
    """
    PyTorch Dataset wrapping FER-2013 image directories.

    Loads 48x48 grayscale face images from the directory structure
    and applies the given transforms.

    Args:
        root_dir: Path to split directory (e.g., data/raw/fer2013/train)
        transform: Optional torchvision transform pipeline
    """

    def __init__(self, root_dir: str | Path, transform: Optional[transforms.Compose] = None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Build list of (image_path, label_index) tuples
        self.samples: list[tuple[Path, int]] = []
        self.class_to_idx = {cls: idx for idx, cls in enumerate(EMOTION_CLASSES)}

        for emotion_name in EMOTION_CLASSES:
            emotion_dir = self.root_dir / emotion_name
            if not emotion_dir.exists():
                continue
            label = self.class_to_idx[emotion_name]
            for img_path in sorted(emotion_dir.glob("*")):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.samples.append((img_path, label))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No images found in {self.root_dir}. "
                f"Run `python -m facex.data.download` first."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load as grayscale
        image = Image.open(img_path).convert("L")

        if self.transform:
            image = self.transform(image)
        else:
            # Default: just convert to tensor and normalize to [0, 1]
            image = transforms.ToTensor()(image)

        return image, label

    def get_class_distribution(self) -> dict[str, int]:
        """Return count of samples per emotion class."""
        dist = {cls: 0 for cls in EMOTION_CLASSES}
        for _, label in self.samples:
            dist[EMOTION_CLASSES[label]] += 1
        return dist


# =============================================================
# Transform Pipelines
# =============================================================

def get_train_transforms(image_size: int = 48) -> transforms.Compose:
    """
    Training transforms with data augmentation.

    Augmentation strategy:
    - Random horizontal flip (face symmetry is largely preserved)
    - Small random rotation (+-10 degrees for natural head tilt)
    - Random affine for slight translation/scale variation
    - Random brightness/contrast jitter
    - Normalize using dataset statistics
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
        ),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=FER2013_MEAN, std=FER2013_STD),
    ])


def get_val_transforms(image_size: int = 48) -> transforms.Compose:
    """
    Validation/test transforms — no augmentation, only resize + normalize.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=FER2013_MEAN, std=FER2013_STD),
    ])


# =============================================================
# DataLoader Factory
# =============================================================

def create_dataloaders(
    data_root: str | Path,
    batch_size: int = 64,
    val_split: float = 0.2,
    image_size: int = 48,
    num_workers: int = 0,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """
    Create train, validation, and test DataLoaders.

    The FER-2013 msambare version provides train/ and test/ splits.
    We further split the train/ into train and validation sets using
    a stratified random split to preserve class ratios.

    Args:
        data_root: Path to data/raw/fer2013/ directory
        batch_size: Batch size for all loaders
        val_split: Fraction of training data to use for validation
        image_size: Target image size (default 48 for FER-2013)
        num_workers: DataLoader worker processes (0 = main thread)
        seed: Random seed for reproducible splits

    Returns:
        Dict with keys 'train', 'val', 'test' mapping to DataLoaders
    """
    data_root = Path(data_root)

    # Load full training set (we'll split it ourselves)
    full_train = FER2013Dataset(
        root_dir=data_root / "train",
        transform=None,  # We'll set transforms on the subsets
    )

    # Stratified split: maintain class ratios in train/val
    train_indices, val_indices = _stratified_split(
        labels=[label for _, label in full_train.samples],
        val_fraction=val_split,
        seed=seed,
    )

    # Create subset datasets with appropriate transforms
    train_dataset = _TransformedSubset(full_train, train_indices, get_train_transforms(image_size))
    val_dataset = _TransformedSubset(full_train, val_indices, get_val_transforms(image_size))

    # Test set
    test_dataset = FER2013Dataset(
        root_dir=data_root / "test",
        transform=get_val_transforms(image_size),
    )

    # Build DataLoaders
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }

    # Print split info
    print(f"\nDataLoader Summary:")
    print(f"  Train : {len(train_dataset):,} samples ({len(loaders['train']):,} batches)")
    print(f"  Val   : {len(val_dataset):,} samples ({len(loaders['val']):,} batches)")
    print(f"  Test  : {len(test_dataset):,} samples ({len(loaders['test']):,} batches)")
    print(f"  Batch : {batch_size}")
    print(f"  Image : {image_size}x{image_size} grayscale")

    return loaders


# =============================================================
# Internal Utilities
# =============================================================

class _TransformedSubset(Dataset):
    """
    A Subset that applies a specific transform, overriding the parent's.
    This lets us apply augmentation to training data and not to validation.
    """

    def __init__(self, dataset: FER2013Dataset, indices: list[int], transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img_path, label = self.dataset.samples[self.indices[idx]]
        image = Image.open(img_path).convert("L")
        if self.transform:
            image = self.transform(image)
        return image, label


def _stratified_split(
    labels: list[int],
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    Split indices into train/val while preserving class ratios.

    Args:
        labels: List of integer labels for each sample
        val_fraction: Fraction to hold out for validation
        seed: Random seed

    Returns:
        (train_indices, val_indices)
    """
    rng = np.random.default_rng(seed)
    labels_arr = np.array(labels)
    unique_classes = np.unique(labels_arr)

    train_indices = []
    val_indices = []

    for cls in unique_classes:
        cls_indices = np.where(labels_arr == cls)[0]
        rng.shuffle(cls_indices)

        n_val = max(1, int(len(cls_indices) * val_fraction))
        val_indices.extend(cls_indices[:n_val].tolist())
        train_indices.extend(cls_indices[n_val:].tolist())

    # Shuffle the final lists
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return train_indices, val_indices


# =============================================================
# Standalone: Compute Dataset Statistics
# =============================================================

def compute_dataset_stats(data_root: str | Path) -> tuple[float, float]:
    """
    Compute per-channel mean and std across the entire training set.
    Useful for updating FER2013_MEAN and FER2013_STD constants.
    """
    dataset = FER2013Dataset(
        root_dir=Path(data_root) / "train",
        transform=transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
        ]),
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

    mean_sum = 0.0
    std_sum = 0.0
    n_samples = 0

    for images, _ in loader:
        batch = images.size(0)
        mean_sum += images.mean(dim=[0, 2, 3]).sum().item() * batch
        std_sum += images.std(dim=[0, 2, 3]).sum().item() * batch
        n_samples += batch

    mean = mean_sum / n_samples
    std = std_sum / n_samples

    print(f"Dataset statistics (n={n_samples}):")
    print(f"  Mean: {mean:.4f}")
    print(f"  Std:  {std:.4f}")

    return mean, std
