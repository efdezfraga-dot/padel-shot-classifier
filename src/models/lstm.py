"""Modelo baseline de la Fase 3: BiLSTM sobre secuencias de keypoints."""

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """BiLSTM de 2 capas + pooling temporal (media y máximo) -> softmax.

    Entrada: (batch, T, 51)  — 17 keypoints x (x, y, conf) normalizados.
    """

    def __init__(self, input_size: int = 51, hidden_size: int = 128,
                 num_layers: int = 2, num_classes: int = 10,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        feat = hidden_size * 2 * 2  # bidireccional x (mean-pool + max-pool)
        self.head = nn.Sequential(
            nn.LayerNorm(feat),
            nn.Dropout(dropout),
            nn.Linear(feat, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)                # (B, T, 2*hidden)
        pooled = torch.cat([out.mean(dim=1), out.amax(dim=1)], dim=1)
        return self.head(pooled)
