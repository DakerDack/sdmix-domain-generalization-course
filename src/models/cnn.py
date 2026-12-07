"""Two temporal convolution blocks shared by every course neural method."""

import torch
from torch import nn


class ActivityCNN(nn.Module):
    def __init__(self, channels=3, samples=64, classes=6, bottleneck=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 16, 9), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 9), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten())
        width = ((samples - 8) // 2 - 8) // 2
        if width < 1:
            raise ValueError('Input too short for the two fixed convolution blocks')
        self.bottleneck = nn.Linear(32 * width, bottleneck)
        self.classifier = nn.Linear(bottleneck, classes)

    def features(self, x):
        return self.bottleneck(self.encoder(x))

    def forward(self, x):
        return self.classifier(self.features(x))
