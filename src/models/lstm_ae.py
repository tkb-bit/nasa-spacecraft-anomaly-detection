"""PyTorch LSTM Sequence Predictor for multivariate NASA spacecraft telemetry."""

from __future__ import annotations

import torch
import torch.nn as nn


class TelemetryLSTM(nn.Module):
    """Two-layer LSTM predicting the next sensor telemetry step from a sliding context window."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, input_dim) -> predict primary sensor value at t+1
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)
