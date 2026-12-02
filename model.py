from __future__ import annotations

from typing import Any, Final, Mapping, Union, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES: Final[int] = 3 # {Normal, Arrhythmia, Noise}
WINDOW_SAMPLES: Final[int] = 1000 # точки на відрізку вікна
CNN_TIME_STRIDE: Final[int] = 8 # крок часового пересування
LSTM_HIDDEN_SIZE: Final[int] = 64 # розмір вектора LSTM
LSTM_NUM_LAYERS: Final[int] = 2 # кількість шарів LSTM
ATTENTION_FEATURE_DIM: Final[int] = LSTM_HIDDEN_SIZE * 2 # розмір вектора уваги 


class TemporalAttention(nn.Module):

    def __init__(self, feature_dim: int = ATTENTION_FEATURE_DIM) -> None:
        super().__init__()
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")
        self.feature_dim = feature_dim
        self.projection = nn.Linear(feature_dim, feature_dim, bias=True)
        self.score_vector = nn.Linear(feature_dim, 1, bias=False)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Функція для додаткової уваги над виходами BiLSTM
        - Args:
            sequence: (B, T, D) - вихідна послідовність
        - Returns:
            context: (B, D) - контекстний вектор
            weights: (B, T) - ваги уваги
        """
        if sequence.ndim != 3:
            raise ValueError(
                f"Expected sequence with shape (B, T, D), got {tuple(sequence.shape)}"
            )
        if sequence.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected last dim {self.feature_dim}, got {sequence.shape[-1]}"
            )

        energy = torch.tanh(self.projection(sequence))
        scores = self.score_vector(energy).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        return context, weights


class CardioClassifier(nn.Module):

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        *,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.num_classes = num_classes
        self.use_attention = bool(use_attention)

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
            hidden_size=LSTM_HIDDEN_SIZE,
            num_layers=LSTM_NUM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        if self.use_attention:
            self.attention = TemporalAttention(feature_dim=ATTENTION_FEATURE_DIM)
            classifier_in = ATTENTION_FEATURE_DIM * 3
        else:
            self.attention = None
            classifier_in = ATTENTION_FEATURE_DIM * 2

        # З увагою: [context | avg | max]; без уваги: [avg | max]
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    @overload
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor: ...

    @overload
    def forward(
        self, x: torch.Tensor, return_attention: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Функція для прямого проходження моделі
        Args:
            x: (B, 1, L) - вхідний сигнал
        Returns:
            logits: (B, num_classes) - логіти моделі
            weights: (B, T) - ваги уваги (рівномірні, якщо use_attention=False)
        """
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape (B, 1, L), got {tuple(x.shape)}")
        if x.shape[1] != 1:
            raise ValueError(f"Expected 1 input channel, got {x.shape[1]}")

        feats = self.features(x)
        seq = feats.permute(0, 2, 1).contiguous()
        lstm_out, _ = self.lstm(seq)
        avg_pool = torch.mean(lstm_out, dim=1)
        max_pool = torch.max(lstm_out, dim=1).values
        if self.use_attention:
            assert self.attention is not None
            context, weights = self.attention(lstm_out)
            fused = torch.cat([context, avg_pool, max_pool], dim=-1)
        else:
            # Фіксовані ваги для рівномірного розподілу уваги
            t = lstm_out.shape[1]
            weights = lstm_out.new_full((lstm_out.shape[0], t), 1.0 / float(t))
            fused = torch.cat([avg_pool, max_pool], dim=-1)
        logits = self.classifier(fused)
        if return_attention:
            return logits, weights
        return logits


def use_attention_from_checkpoint(ckpt: Mapping[str, Any]) -> bool:
    """Визначення, чи була модель тренована з увагою"""
    meta = ckpt.get("meta") or {}
    if "use_attention" in meta:
        return bool(meta["use_attention"])
    state = ckpt.get("model_state_dict") or {}
    if any(str(k).startswith("attention.") for k in state):
        return True
    weight = state.get("classifier.0.weight")
    if weight is not None and getattr(weight, "shape", None) is not None:
        return int(weight.shape[1]) == ATTENTION_FEATURE_DIM * 3
    return True


def build_cardio_from_checkpoint(
    ckpt: Mapping[str, Any],
    *,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.3,
) -> CardioClassifier:
    return CardioClassifier(
        num_classes=num_classes,
        dropout=dropout,
        use_attention=use_attention_from_checkpoint(ckpt),
    )
