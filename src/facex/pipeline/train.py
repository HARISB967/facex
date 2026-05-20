"""
FaceX — Offline Model Training Pipeline

Loads configurations, initializes DataLoaders, handles class weighting,
instantiates EmotionCNN, runs the PyTorch training loop with mixed precision,
tracks metrics using TensorBoard/tqdm, and saves checkpoints.
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from facex.data import create_dataloaders, EMOTION_CLASSES
from facex.models import EmotionCNN


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def calculate_class_weights(dataset_dist: Dict[str, int]) -> torch.Tensor:
    """
    Calculate class weights using inverse frequency to handle class imbalance.
    Formula: weight = total_samples / (num_classes * class_samples)
    """
    counts = np.array([dataset_dist[cls] for cls in EMOTION_CLASSES])
    total = counts.sum()
    num_classes = len(EMOTION_CLASSES)

    # Prevent division by zero just in case
    counts = np.maximum(counts, 1)

    weights = total / (num_classes * counts)
    # Normalize weights so they sum to num_classes (or mean is 1)
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> tuple[float, float]:
    """Train the model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Training", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # Mixed precision training if GPU is used
        if scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update progress bar
        current_loss = running_loss / total
        current_acc = 100.0 * correct / total
        pbar.set_postfix(loss=f"{current_loss:.4f}", acc=f"{current_acc:.2f}%")

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model on a validation or test dataset."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description="Train EmotionCNN on FER-2013")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override batch size from config"
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Override learning rate from config"
    )
    parser.add_argument(
        "--no-weights", action="store_true", help="Disable class weighted loss function"
    )
    args = parser.parse_args()

    # 1. Load config
    config = load_config(args.config)

    # Overrides
    epochs = args.epochs if args.epochs is not None else config["training"]["epochs"]
    batch_size = (
        args.batch_size if args.batch_size is not None else config["training"]["batch_size"]
    )
    lr = args.lr if args.lr is not None else config["training"]["learning_rate"]

    # Paths
    checkpoints_dir = Path(config["paths"]["checkpoints"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path(config["paths"]["logs"])
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 2. Setup Device & Mixed Precision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    print("=" * 50)
    print("  FaceX -- EmotionCNN Offline Training Pipeline")
    print("=" * 50)
    print(f"Device:            {device}")
    print(f"Epochs:            {epochs}")
    print(f"Batch Size:        {batch_size}")
    print(f"Learning Rate:     {lr}")
    print(f"Weight Decay:      {config['training']['weight_decay']}")
    print(f"Checkpoint Dir:    {checkpoints_dir.resolve()}")
    print("-" * 50)

    # 3. Create DataLoaders
    raw_data_dir = Path(config["paths"]["raw_data"]) / config["dataset"]["name"]
    loaders = create_dataloaders(
        data_root=raw_data_dir,
        batch_size=batch_size,
        val_split=config["dataset"]["val_split"]
        if "val_split" in config["dataset"]
        else 0.2,
        image_size=config["dataset"]["image_size"],
    )

    # Get dataset distribution for class weighting (computed on train split)
    full_train_dataset = loaders["train"].dataset.dataset
    train_dist = full_train_dataset.get_class_distribution()

    # 4. Loss, Model, Optimizer, Scheduler
    if not args.no_weights:
        print("\nComputing class weights to combat imbalance...")
        class_weights = calculate_class_weights(train_dist).to(device)
        for idx, (cls, weight) in enumerate(zip(EMOTION_CLASSES, class_weights.tolist())):
            print(f"  {cls:12s} (n={train_dist[cls]:5d}) -- Weight: {weight:.3f}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        print("\nUsing standard (unweighted) CrossEntropyLoss...")
        criterion = nn.CrossEntropyLoss()

    model = EmotionCNN(
        num_classes=config["dataset"]["num_classes"],
        dropout=config["model"]["dropout"],
        batch_norm=config["model"]["batch_norm"],
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=config["training"]["weight_decay"],
    )

    # Cosine annealing scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    # TensorBoard writer
    writer = SummaryWriter(log_dir=str(logs_dir / f"run_{int(time.time())}"))

    # 5. Training Loop
    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience = config["training"]["early_stopping_patience"]
    patience_counter = 0

    print("\nStarting training loop...")
    for epoch in range(1, epochs + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, scaler
        )
        val_loss, val_acc = validate(model, loaders["val"], criterion, device)

        scheduler.step()
        epoch_time = time.time() - start_time

        # Logging to TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("LearningRate", scheduler.get_last_lr()[0], epoch)

        print(
            f"Epoch {epoch:2d}/{epochs:2d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100.0:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100.0:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )

        # Save Best Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "config": config,
            }
            torch.save(checkpoint, checkpoints_dir / "best_model.pth")
            print("  --> Saved new best checkpoint.")
        else:
            patience_counter += 1

        # Save Latest Checkpoint
        latest_checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "config": config,
        }
        torch.save(latest_checkpoint, checkpoints_dir / "latest_model.pth")

        # Early Stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch} epochs (no validation loss improvement for {patience} epochs).")
            break

    # 6. Test Evaluation
    print("\nTraining completed. Evaluating best model on held-out test set...")
    best_checkpoint = torch.load(checkpoints_dir / "best_model.pth", map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_loss, test_acc = validate(model, loaders["test"], criterion, device)
    print(f"\nFinal Test Set Results (Best Model):")
    print(f"  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc * 100.0:.2f}%")

    # Update metadata file with best results
    metadata = {
        "best_epoch": best_checkpoint["epoch"],
        "best_val_loss": float(best_checkpoint["val_loss"]),
        "best_val_acc": float(best_checkpoint["val_acc"]),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "timestamp": time.time(),
    }
    with open(checkpoints_dir / "training_summary.yaml", "w") as f:
        yaml.safe_dump(metadata, f)

    writer.close()
    print("=" * 50)


if __name__ == "__main__":
    main()
