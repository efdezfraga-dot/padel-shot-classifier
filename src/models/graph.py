"""
Grafo del esqueleto COCO-17 para la ST-GCN.

Construye la matriz de adyacencia normalizada que define qué articulaciones
están físicamente conectadas. Esta es la información estructural que la
ST-GCN aporta y de la que carecen LSTM/TCN: sabe que la muñeca cuelga del
codo y este del hombro *antes* de ver un solo dato.

Estrategia de particionado espacial "distance" (ST-GCN original, Yan 2018):
  A[0] = identidad (self-loops)
  A[1] = vecinos a distancia 1 en el grafo
Cada partición tiene su propio peso aprendible en la convolución espacial.
"""

import numpy as np

NUM_KEYPOINTS = 17

# Aristas del esqueleto COCO-17 (mismos "huesos" que el dibujo)
COCO_EDGES = [
    (5, 7), (7, 9),        # brazo izquierdo: hombro-codo-muñeca
    (6, 8), (8, 10),       # brazo derecho
    (5, 6),                # hombros
    (5, 11), (6, 12),      # torso
    (11, 12),              # caderas
    (11, 13), (13, 15),    # pierna izquierda
    (12, 14), (14, 16),    # pierna derecha
    (0, 1), (0, 2),        # nariz-ojos
    (1, 3), (2, 4),        # ojos-orejas
    (3, 5), (4, 6),        # orejas-hombros
]


def build_adjacency() -> np.ndarray:
    """Devuelve A de forma (2, 17, 17): [self-loops, vecinos] normalizada.

    Normalización simétrica D^-1/2 (A) D^-1/2 por partición, que estabiliza
    la escala de las activaciones al agregar vecinos.
    """
    identity = np.eye(NUM_KEYPOINTS, dtype=np.float32)

    neighbor = np.zeros((NUM_KEYPOINTS, NUM_KEYPOINTS), dtype=np.float32)
    for i, j in COCO_EDGES:
        neighbor[i, j] = 1.0
        neighbor[j, i] = 1.0

    A = np.stack([identity, _normalize(neighbor)])
    return A


def _normalize(adj: np.ndarray) -> np.ndarray:
    """Normalización simétrica D^-1/2 A D^-1/2."""
    degree = adj.sum(axis=1)
    d_inv_sqrt = np.zeros_like(degree)
    nz = degree > 0
    d_inv_sqrt[nz] = degree[nz] ** -0.5
    D = np.diag(d_inv_sqrt)
    return (D @ adj @ D).astype(np.float32)
