"""
Carga del modelo entrenado y clasificación de ventanas de keypoints (Fase 5).

Reutiliza ShotDataset (sin augmentación) para transformar cada ventana
exactamente igual que en entrenamiento — misma normalización y, si el
modelo lo usa, mismos canales de velocidad. La configuración (arch,
clases, nº de canales) se infiere del propio checkpoint.
"""

import numpy as np
import torch

from src.datasets.shot_dataset import ShotDataset
from src.training.trainer import build_model

NUM_KEYPOINTS = 17


def _infer_features_per_kp(arch: str, state_dict: dict) -> int:
    """Deduce si el modelo usa 3 o 5 canales por keypoint (velocidad)."""
    if arch == "lstm":
        input_size = state_dict["lstm.weight_ih_l0"].shape[1]
    else:  # stgcn: data_bn es BatchNorm1d(C*V)
        input_size = state_dict["data_bn.weight"].shape[0]
    return input_size // NUM_KEYPOINTS


class ShotClassifier:
    def __init__(self, ckpt_path, device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.arch = ckpt["arch"]
        self.classes = ckpt["classes"]
        self.features_per_kp = _infer_features_per_kp(self.arch, ckpt["model"])
        self.use_velocity = self.features_per_kp == 5
        self.layout = "graph" if self.arch == "stgcn" else "flat"
        self.device = device

        model, _ = build_model(self.arch, len(self.classes), device,
                               self.features_per_kp)
        model.load_state_dict(ckpt["model"])
        model.eval()
        self.model = model

    def _to_tensor(self, seq: np.ndarray) -> torch.Tensor:
        """Aplica la MISMA transformación que en entrenamiento (sin augment)."""
        entry = {"seq": seq.astype(np.float32), "clase": self.classes[0],
                 "stem": "_", "jugador": "_", "confianza": "alta"}
        ds = ShotDataset([entry], self.classes, augment=False,
                         layout=self.layout, use_velocity=self.use_velocity)
        return ds[0][0]

    @torch.no_grad()
    def classify(self, seq: np.ndarray):
        """Clasifica una ventana (T, 17, 3). Devuelve (clase, confianza)."""
        x = self._to_tensor(seq).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        idx = int(probs.argmax())
        return self.classes[idx], float(probs[idx])

    @torch.no_grad()
    def classify_batch(self, seqs: list):
        """Clasifica varias ventanas. Devuelve lista de (clase, confianza)."""
        if not seqs:
            return []
        x = torch.stack([self._to_tensor(s) for s in seqs]).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)
        idxs = probs.argmax(dim=1)
        return [(self.classes[int(i)], float(probs[k, i]))
                for k, i in enumerate(idxs)]
