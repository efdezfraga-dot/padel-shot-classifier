"""
Detector de impacto aprendido para inferencia (Fase 5).

Carga el ImpactNet entrenado y, dado el stream de pose de un jugador (a fps
nativo), devuelve los frames de impacto como picos de la probabilidad
predicha. Remuestrea a target_fps internamente (el modelo se entrenó a 25
fps) y mapea los picos de vuelta a frames del vídeo original.
"""

import numpy as np
import torch
from scipy.signal import find_peaks

from src.datasets.impact_dataset import window_features
from src.inference.pipeline import resample_to_fps
from src.models.impact_net import ImpactNet


class ImpactDetector:
    def __init__(self, ckpt_path, device, target_fps=25):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.window = ckpt["window"]
        self.use_velocity = ckpt["use_velocity"]
        self.target_fps = target_fps
        self.device = device
        model = ImpactNet(in_channels=ckpt["in_channels"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        self.model = model

    @torch.no_grad()
    def detect(self, dense_seq, start_frame, fps, thr=0.8, distance=15):
        """dense_seq: (N,17,3) del slot a fps nativo, sobre frames
        [start_frame, ...]. Devuelve [(frame_impacto_nativo, prob)]."""
        seq_rs, idxs = resample_to_fps(dense_seq, fps, self.target_fps)
        L = seq_rs.shape[0]
        half = self.window // 2
        centers = list(range(half, L - half))
        if not centers:
            return []
        batch = np.stack([window_features(seq_rs[c - half: c + half + 1],
                                          self.use_velocity) for c in centers])
        x = torch.from_numpy(batch.astype(np.float32)).to(self.device)
        probs = torch.sigmoid(self.model(x)).cpu().numpy()
        peaks, _ = find_peaks(probs, height=thr, distance=distance)
        # peak (índice en 'centers', espacio 25fps) -> frame nativo original
        return [(int(start_frame + idxs[centers[p]]), float(probs[p]))
                for p in peaks]
