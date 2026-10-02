
from __future__ import annotations

from typing import Final

import torch
import torch.nn as nn

NUM_CLASSES: Final[int] = 3
WINDOW_SAMPLES: Final[int] = 1000

class CardioClassifier(nn.Module):

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.num_classes = num_classes

        self.features = nn.Sequential(

            nn.Conv1d(1, 32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape (B, 1, L), got {tuple(x.shape)}")
        if x.shape[1] != 1:
            raise ValueError(f"Expected 1 input channel, got {x.shape[1]}")

        feats = self.features(x)

        seq = feats.permute(0, 2, 1).contiguous()

        lstm_out, _ = self.lstm(seq)
        avg_pool = torch.mean(lstm_out, dim=1)  # (B, 128)
        max_pool = torch.max(lstm_out, dim=1).values  # (B, 128)
        pooled = torch.cat([avg_pool, max_pool], dim=-1)  # (B, 256)
        logits = self.classifier(pooled)
        return logits
