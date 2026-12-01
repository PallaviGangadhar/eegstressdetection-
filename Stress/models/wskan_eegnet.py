"""WS-KAN-EEGNet architecture, copied verbatim from the training pipeline
(wskan_eegnet_pipeline.py) so the saved checkpoint loads with strict=True."""

import numpy as np
import torch
from torch import nn


class HaarWavelet(nn.Module):
    """Fixed one-level Haar approximation/detail transform over time."""

    def __init__(self):
        super().__init__()
        s = 1.0 / np.sqrt(2.0)
        self.register_buffer(
            "filters",
            torch.tensor([[[s, s]], [[s, -s]]], dtype=torch.float32),
        )

    def forward(self, x):
        # x: B,1,C,T. Apply two filters independently to every channel.
        b, _, c, _ = x.shape
        z = x.squeeze(1)  # B,C,T
        filt = self.filters.to(dtype=x.dtype).repeat(c, 1, 1)
        z = nn.functional.conv1d(z, filt, stride=2, groups=c)
        return z.reshape(b, c, 2, -1).permute(0, 2, 1, 3)


class KANLinear(nn.Module):
    """KAN-style layer using learnable triangular (piecewise-linear B-spline) bases."""

    def __init__(self, in_features, out_features, grid_size=5):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, grid_size))
        self.register_buffer("grid", torch.linspace(-2.0, 2.0, grid_size))
        self.grid_size = grid_size
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x):
        x = torch.tanh(x) * 2.0
        step = 4.0 / (self.grid_size - 1)
        basis = torch.relu(1.0 - torch.abs((x.unsqueeze(-1) - self.grid.view(1, 1, -1)) / step))
        return self.base(x) + torch.einsum("big,oig->bo", basis, self.weight)


class WSKANEEGNet(nn.Module):
    """Haar wavelet bands -> EEGNet-style CNN -> KAN classifier."""

    def __init__(self, channels, samples, dropout=0.5):
        super().__init__()
        self.wavelet = HaarWavelet()
        self.temporal = nn.Sequential(
            nn.Conv2d(2, 16, (1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(16), nn.ELU(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(16, 32, (channels, 1), groups=16, bias=False),
            nn.BatchNorm2d(32), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(32, 32, (1, 9), padding=(0, 4), groups=32, bias=False),
            nn.Conv2d(32, 64, (1, 1), bias=False),
            nn.BatchNorm2d(64), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, channels, samples)
            dim = self.features(dummy).shape[1]
        self.projection = nn.Sequential(
            nn.Linear(dim, 64), nn.LayerNorm(64), nn.ELU(), nn.Dropout(dropout)
        )
        self.kan = KANLinear(64, 2, grid_size=5)

    def features(self, x):
        x = self.wavelet(x.unsqueeze(1))  # B,2,C,T/2
        x = self.temporal(x)
        x = self.spatial(x)               # B,32,1,T/8
        x = self.separable(x)             # B,64,1,T/32
        return x.flatten(1)

    def forward(self, x):
        return self.kan(self.projection(self.features(x)))
