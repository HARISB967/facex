"""Quick smoke test for the DataLoader pipeline."""

import sys
sys.path.insert(0, "src")

from facex.data import create_dataloaders, EMOTION_CLASSES

print("Creating DataLoaders...")
loaders = create_dataloaders(
    data_root="data/raw/fer2013",
    batch_size=64,
    val_split=0.2,
    image_size=48,
)

# Grab one batch from each split
for split_name, loader in loaders.items():
    images, labels = next(iter(loader))
    print(f"\n[{split_name.upper()}] Batch shape: {images.shape}, Labels shape: {labels.shape}")
    print(f"  Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Label sample: {[EMOTION_CLASSES[l] for l in labels[:8].tolist()]}")

print("\n[OK] DataLoader pipeline is working correctly!")
