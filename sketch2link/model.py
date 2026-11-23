"""128 → 256 → 256 → 128 → 5 MLP，输出严格物理参数域。"""

import torch
from torch import nn
from .kinematics import DOMAIN_MARGIN
from .parameterization import encode_numpy, decode_numpy


class InverseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )

    def forward(self, curve):
        z = self.network(curve.reshape(-1, 128))
        a = 0.12 + 0.53 * torch.sigmoid(z[:, 0])
        total_min = 1 + a + DOMAIN_MARGIN
        total = total_min + (3.8 - total_min) * torch.sigmoid(z[:, 1])
        delta = (1 - a - DOMAIN_MARGIN) * torch.tanh(z[:, 2])
        return torch.stack(
            [
                a,
                (total + delta) / 2,
                (total - delta) / 2,
                -0.5 + 3.3 * torch.sigmoid(z[:, 3]),
                -1.4 + 2.8 * torch.sigmoid(z[:, 4]),
            ],
            dim=1,
        )
