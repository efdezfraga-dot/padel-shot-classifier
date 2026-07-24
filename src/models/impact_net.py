"""Detector de impacto: TCN 1D pequeño sobre una ventana de pose."""

import torch
import torch.nn as nn


class ImpactNet(nn.Module):
    """Entrada (batch, V*C, T) -> logit de impacto del frame central.

    Convoluciones 1D dilatadas sobre el tiempo (campo receptivo amplio con
    pocas capas), pooling global y cabeza lineal.
    """

    def __init__(self, in_channels=51, hidden=64, dropout=0.3):
        super().__init__()
        def block(cin, cout, dilation):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=3, padding=dilation,
                          dilation=dilation),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        self.net = nn.Sequential(
            block(in_channels, hidden, 1),
            block(hidden, hidden, 2),
            block(hidden, hidden, 4),
        )
        self.head = nn.Linear(hidden * 2, 1)  # mean + max pool

    def forward(self, x):
        h = self.net(x)                       # (B, hidden, T)
        pooled = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.head(pooled).squeeze(1)   # (B,)
