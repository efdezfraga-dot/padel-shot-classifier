"""
ST-GCN (Spatial-Temporal Graph Convolutional Network) — Fase 4.

Adaptación del modelo de Yan et al. (2018) al esqueleto COCO-17 y a
secuencias cortas de golpes de pádel. Cada bloque alterna:
  - Convolución ESPACIAL sobre el grafo: agrega información entre
    articulaciones conectadas (muñeca<-codo<-hombro), con un peso por
    partición de la adyacencia.
  - Convolución TEMPORAL (tipo TCN): agrega a lo largo del tiempo.

Entrada: (batch, C=3, T=45, V=17)  — canales (x, y, conf) por keypoint.
"""

import torch
import torch.nn as nn


class SpatialGraphConv(nn.Module):
    """Convolución de grafo: proyecta a K particiones y agrega por A."""

    def __init__(self, in_channels: int, out_channels: int, num_partitions: int):
        super().__init__()
        self.num_partitions = num_partitions
        self.conv = nn.Conv2d(in_channels, out_channels * num_partitions,
                              kernel_size=1)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V) ; A: (K, V, V)
        n, _, t, v = x.size()
        x = self.conv(x)
        x = x.view(n, self.num_partitions, -1, t, v)
        # suma sobre particiones de (features_k · A_k)
        x = torch.einsum("nkctv,kvw->nctw", x, A)
        return x.contiguous()


class STGCNBlock(nn.Module):
    """Conv espacial de grafo + conv temporal, con conexión residual."""

    def __init__(self, in_channels: int, out_channels: int,
                 num_partitions: int, stride: int = 1, dropout: float = 0.3):
        super().__init__()
        self.gcn = SpatialGraphConv(in_channels, out_channels, num_partitions)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(9, 1),
                      stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x = self.gcn(x, A)
        x = self.tcn(x)
        return self.relu(x + res)


class STGCN(nn.Module):
    """ST-GCN para clasificación de golpes."""

    def __init__(self, adjacency: torch.Tensor, in_channels: int = 3,
                 num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        # A no es parámetro entrenable, pero debe viajar con el modelo (device)
        self.register_buffer("A", adjacency)
        num_partitions = adjacency.size(0)

        self.data_bn = nn.BatchNorm1d(in_channels * adjacency.size(1))
        self.blocks = nn.ModuleList([
            STGCNBlock(in_channels, 64, num_partitions, dropout=dropout),
            STGCNBlock(64, 64, num_partitions, dropout=dropout),
            STGCNBlock(64, 128, num_partitions, stride=2, dropout=dropout),
            STGCNBlock(128, 128, num_partitions, dropout=dropout),
            STGCNBlock(128, 256, num_partitions, stride=2, dropout=dropout),
            STGCNBlock(256, 256, num_partitions, dropout=dropout),
        ])
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V)
        n, c, t, v = x.size()
        # BatchNorm sobre C*V (normaliza cada coordenada de cada articulación)
        x = x.permute(0, 1, 3, 2).reshape(n, c * v, t)
        x = self.data_bn(x)
        x = x.reshape(n, c, v, t).permute(0, 1, 3, 2).contiguous()

        for block in self.blocks:
            x = block(x, self.A)

        # global average pooling sobre T y V
        x = x.mean(dim=(2, 3))
        return self.fc(x)
