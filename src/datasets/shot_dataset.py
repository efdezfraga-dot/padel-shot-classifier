"""
Dataset de secuencias de golpes (Fase 3).

Carga los .npz + manifiestos de data/keypoints/ y sirve tensores
normalizados al modelo temporal:

- Normalización (por secuencia): centrado en el punto medio de las caderas
  de cada frame y escala por la longitud mediana del torso -> invarianza a
  la posición en pista y a la distancia a cámara (near y far se vuelven
  comparables).
- Augmentación (solo train):
    * flip horizontal: espeja coordenadas e intercambia keypoints
      izquierda/derecha Y la etiqueta (drive <-> reves, etc.)
    * desplazamiento temporal aleatorio (±3 frames, borde replicado)
    * jitter gaussiano sobre las coordenadas normalizadas
- El canal de confianza se conserva: 0 marca frames interpolados y el
  modelo puede aprender a desconfiar de ellos.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Pares (izquierda, derecha) del esqueleto COCO-17 a intercambiar en el flip
KP_FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
                 (13, 14), (15, 16)]
L_HIP, R_HIP, L_SHOULDER, R_SHOULDER = 11, 12, 5, 6


def apply_class_merge(classes: list, class_merge: dict | None) -> list:
    """Lista de clases del modelo tras aplicar el merge (orden preservado).

    p. ej. classes=[...bandeja, vibora...], merge={bandeja: vibora}
    -> bandeja desaparece y sus muestras van a vibora.
    """
    merge = class_merge or {}
    return list(dict.fromkeys(merge.get(c, c) for c in classes))


def load_entries(keypoints_dir: Path, class_merge: dict | None = None) -> list:
    """Carga todas las secuencias con sus metadatos del manifiesto.

    Si se da class_merge, remapea la etiqueta de cada secuencia (las etiquetas
    en disco NO se tocan: el merge es solo para esta carga).
    """
    merge = class_merge or {}
    entries = []
    keypoints_dir = Path(keypoints_dir)
    for man_path in sorted(keypoints_dir.glob("*_manifest.csv")):
        stem = man_path.name[: -len("_manifest.csv")]
        sequences = np.load(keypoints_dir / f"{stem}.npz")["sequences"]
        with open(man_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                clase = merge.get(row["clase"], row["clase"])
                entries.append({
                    "stem": stem,
                    "seq": sequences[int(row["seq_index"])],
                    "clase": clase,
                    "jugador": row["jugador"],
                    "confianza": row["confianza"],
                })
    return entries


def split_entries(entries: list, split_cfg: dict,
                  exclude_dudosa_from_eval: bool = True) -> dict:
    """Separa por vídeo según config. Las 'dudosa' solo van a train."""
    stems = {name: set(videos) for name, videos in split_cfg.items()}
    out = {"train": [], "val": [], "test": []}
    for e in entries:
        for name in out:
            if e["stem"] in stems.get(name, set()):
                if (name != "train" and exclude_dudosa_from_eval
                        and e["confianza"] == "dudosa"):
                    break
                out[name].append(e)
                break
    return out


def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """(T, 17, 3) en píxeles -> coords centradas en cadera y a escala torso."""
    coords = seq[..., :2].astype(np.float32).copy()
    conf = seq[..., 2:].astype(np.float32)

    hip = (coords[:, L_HIP] + coords[:, R_HIP]) / 2.0          # (T, 2)
    shoulder = (coords[:, L_SHOULDER] + coords[:, R_SHOULDER]) / 2.0
    torso = np.linalg.norm(shoulder - hip, axis=1)             # (T,)
    valid = torso > 1e-3
    scale = float(np.median(torso[valid])) if valid.any() else 1.0
    scale = max(scale, 1e-3)

    coords = (coords - hip[:, None, :]) / scale
    return np.concatenate([coords, conf], axis=-1)


def flip_sequence(seq: np.ndarray) -> np.ndarray:
    """Espejo horizontal de una secuencia YA normalizada (x -> -x) con
    intercambio de keypoints izquierda/derecha."""
    flipped = seq.copy()
    flipped[..., 0] = -flipped[..., 0]
    for left, right in KP_FLIP_PAIRS:
        flipped[:, [left, right]] = flipped[:, [right, left]]
    return flipped


def build_flip_map(classes: list) -> dict:
    """Etiqueta resultante al espejar: drive <-> reves (y variantes)."""
    mapping = {}
    for c in classes:
        if "drive" in c:
            target = c.replace("drive", "reves")
        elif "reves" in c:
            target = c.replace("reves", "drive")
        else:
            target = c
        mapping[c] = target if target in classes else c
    return mapping


class ShotDataset(Dataset):
    """Sirve (T, 17*3) float32 + índice de clase."""

    def __init__(self, entries: list, classes: list, augment: bool = False,
                 jitter_std: float = 0.02, max_shift: int = 3, seed: int = 0,
                 layout: str = "flat", use_velocity: bool = False):
        """layout: 'flat' -> (T, V*C) para LSTM; 'graph' -> (C, T, V) para
        ST-GCN. use_velocity añade 2 canales (dx, dy) por keypoint: C pasa
        de 3 (x,y,conf) a 5 (x,y,conf,dx,dy)."""
        if layout not in ("flat", "graph"):
            raise ValueError(f"layout desconocido: {layout}")
        self.entries = entries
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.flip_map = build_flip_map(self.classes)
        self.augment = augment
        self.jitter_std = jitter_std
        self.max_shift = max_shift
        self.layout = layout
        self.use_velocity = use_velocity
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.entries)

    def labels(self) -> list:
        return [self.class_to_idx[e["clase"]] for e in self.entries]

    def __getitem__(self, i: int):
        entry = self.entries[i]
        seq = normalize_sequence(entry["seq"])
        label = entry["clase"]

        if self.augment:
            if self.rng.random() < 0.5:
                seq = flip_sequence(seq)
                label = self.flip_map[label]
            shift = int(self.rng.integers(-self.max_shift,
                                          self.max_shift + 1))
            if shift != 0:
                idx = np.clip(np.arange(seq.shape[0]) + shift, 0,
                              seq.shape[0] - 1)
                seq = seq[idx]
            if self.jitter_std > 0:
                seq = seq.copy()
                seq[..., :2] += self.rng.normal(
                    0.0, self.jitter_std, size=seq[..., :2].shape
                ).astype(np.float32)

        seq = seq.astype(np.float32)

        if self.use_velocity:
            # velocidad = diferencia temporal de (x, y); v[0]=0. Se calcula
            # DESPUÉS de la augmentación para que sea coherente con el flip
            # (que niega x) y el shift temporal.
            vel = np.zeros_like(seq[..., :2])
            vel[1:] = seq[1:, :, :2] - seq[:-1, :, :2]
            seq = np.concatenate([seq, vel], axis=-1)  # (T, V, 5)

        if self.layout == "flat":
            x = torch.from_numpy(seq.reshape(seq.shape[0], -1))  # (T, V*C)
        else:  # graph: (T, V, C) -> (C, T, V)
            x = torch.from_numpy(seq.transpose(2, 0, 1))         # (C, T, V)
        y = self.class_to_idx[label]
        return x, y
