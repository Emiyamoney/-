"""
MLP residual learner — input features -> predicted residual (actual - SVD prediction).
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from config import MLP_HIDDEN_1, MLP_HIDDEN_2, MLP_DROPOUT


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, MLP_HIDDEN_1),
            nn.BatchNorm1d(MLP_HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(MLP_HIDDEN_1, MLP_HIDDEN_2),
            nn.BatchNorm1d(MLP_HIDDEN_2),
            nn.ReLU(),
            nn.Dropout(MLP_DROPOUT),
            nn.Linear(MLP_HIDDEN_2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # output: residual
