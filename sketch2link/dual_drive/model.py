import numpy as np
import torch
from torch import nn
from .design import LOWER, UPPER


class GeometryMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )
        self.register_buffer("lower", torch.tensor(LOWER, dtype=torch.float32))
        self.register_buffer("width", torch.tensor(UPPER - LOWER, dtype=torch.float32))

    def forward(self, curve):
        return self.lower + self.width * torch.sigmoid(self.layers(curve.reshape(-1, 128)))
