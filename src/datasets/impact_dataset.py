"""
Dataset para el detector de impacto aprendido.

De los streams continuos (data/streams/) muestrea ventanas de longitud fija
en offsets variados: la etiqueta es 1 si el frame CENTRAL está a <= tol
frames de un impacto real, 0 si no. Así el modelo aprende la firma cinemática
del contacto (deceleración de muñeca, extensión del brazo) en vez de asumir
una posición fija.

- Positivos: ventanas centradas cerca de un impacto.
- Negativos: el resto — incluidos los "difíciles" (preparación,
  acompañamiento) a pocos frames del impacto, que son los que hunden al
  detector por umbral.
- Augmentación: flip horizontal (no cambia la etiqueta de impacto) + jitter.
"""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.shot_dataset import flip_sequence, normalize_sequence


def _finalize(seq, use_velocity):
    """(T,V,3) normalizado -> (V*C, T) para el modelo, con velocidad opcional."""
    if use_velocity:
        vel = np.zeros_like(seq[..., :2])
        vel[1:] = seq[1:, :, :2] - seq[:-1, :, :2]
        seq = np.concatenate([seq, vel], axis=-1)
    return seq.transpose(2, 0, 1).reshape(-1, seq.shape[0]).astype(np.float32)


def window_features(seq_win, use_velocity):
    """Transform completo (normaliza + velocidad + aplana) SIN augmentación.
    Compartido por el entrenamiento (camino sin augment) y la inferencia."""
    return _finalize(normalize_sequence(seq_win), use_velocity)


def load_streams(streams_dir, videos=None):
    """Carga segmentos de los vídeos indicados (o todos)."""
    streams_dir = Path(streams_dir)
    segments = []
    for pkl in sorted(streams_dir.glob("*.pkl")):
        if videos is not None and pkl.stem not in videos:
            continue
        with open(pkl, "rb") as f:
            for seg in pickle.load(f):
                seg["video"] = pkl.stem
                segments.append(seg)
    return segments


class ImpactWindowDataset(Dataset):
    def __init__(self, segments, window=31, tol=2, neg_per_pos=3,
                 augment=False, use_velocity=False, jitter_std=0.02, seed=0):
        self.window = window
        self.half = window // 2
        self.tol = tol
        self.augment = augment
        self.use_velocity = use_velocity
        self.jitter_std = jitter_std
        self.rng = np.random.default_rng(seed)

        # índice de muestras: (segmento, centro, etiqueta)
        self.samples = []
        for si, seg in enumerate(segments):
            L = seg["seq"].shape[0]
            imp = set(seg["impacts"])
            centers = range(self.half, L - self.half)
            pos, neg = [], []
            for c in centers:
                is_pos = any(abs(c - i) <= tol for i in imp)
                (pos if is_pos else neg).append(c)
            # balancear: neg_per_pos negativos por cada positivo
            self.rng.shuffle(neg)
            neg = neg[:max(len(pos) * neg_per_pos, 1)]
            for c in pos:
                self.samples.append((si, c, 1))
            for c in neg:
                self.samples.append((si, c, 0))
        self.segments = segments

    def __len__(self):
        return len(self.samples)

    def labels(self):
        return [s[2] for s in self.samples]

    def __getitem__(self, i):
        si, c, y = self.samples[i]
        seq = self.segments[si]["seq"][c - self.half: c + self.half + 1]
        seq = normalize_sequence(seq)
        if self.augment:
            if self.rng.random() < 0.5:
                seq = flip_sequence(seq)
            if self.jitter_std > 0:
                seq = seq.copy()
                seq[..., :2] += self.rng.normal(
                    0, self.jitter_std, seq[..., :2].shape).astype(np.float32)
        x = _finalize(seq, self.use_velocity)  # (V*C, T)
        return torch.from_numpy(x), y
