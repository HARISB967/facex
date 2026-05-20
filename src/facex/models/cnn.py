"""
FaceX — Convolutional Neural Network Architecture

A VGG-style CNN optimized for 48x48 grayscale face expression images.
Uses batch normalization to stabilize training and dropout to prevent overfitting.
"""

import torch
import torch.nn as nn


class EmotionCNN(nn.Module):
    """
    4-Block CNN for Facial Expression Recognition on 48x48 grayscale images.
    Input shape: (batch_size, 1, 48, 48)
    Output shape: (batch_size, 7)
    """

    def __init__(self, num_classes: int = 7, dropout: float = 0.4, batch_norm: bool = True):
        super().__init__()

        # Conv Block 1: Input 1x48x48 -> Output 64x24x24
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout * 0.5) if dropout > 0 else nn.Identity(),
        )

        # Conv Block 2: Input 64x24x24 -> Output 128x12x12
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout * 0.7) if dropout > 0 else nn.Identity(),
        )

        # Conv Block 3: Input 128x12x12 -> Output 256x6x6
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
        )

        # Conv Block 4: Input 256x6x6 -> Output 512x3x3
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
        )

        # Fully Connected Block
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 3 * 3, 256),
            nn.BatchNorm1d(256) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 1.25 if dropout * 1.25 < 1.0 else 0.8),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    # Smoke test input
    model = EmotionCNN()
    x = torch.randn(2, 1, 48, 48)
    y = model(x)
    print("Input shape: ", x.shape)
    print("Output shape:", y.shape)
    print("Num params:  ", sum(p.numel() for p in model.parameters() if p.requires_grad))
