"""
Filtro de plano: distingue la vista de la cámara principal (fija) de
repeticiones, primeros planos y otros ángulos de la retransmisión.

Método: correlación de Pearson entre una miniatura en escala de grises de
cada frame y una miniatura de referencia de la vista principal. Como la
cámara principal es fija y la pista domina el encuadre, sus frames
correlacionan muy alto entre sí (~0.9+); cualquier otro plano cae en picado.

Robustez:
- Histéresis: el estado solo cambia tras `switch_frames` frames consecutivos
  que lo contradigan (absorbe flashes, grafismos y cortinillas). El cambio
  se registra por tanto con ~switch_frames de retardo (~0.5 s a 25 fps),
  asumible para descartar repeticiones.
- Referencia adaptativa: se actualiza lentamente mientras estamos en vista
  principal, para absorber cambios de iluminación a lo largo del partido.
"""

import json
from pathlib import Path

import cv2
import numpy as np

THUMB_SIZE = (64, 36)  # (ancho, alto) de la miniatura de comparación


def _thumbnail(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, THUMB_SIZE,
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Correlación de Pearson entre dos miniaturas (invariante a brillo)."""
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    if denom == 0:
        return 0.0
    return float((a * b).sum() / denom)


class SceneFilter:
    """Clasifica cada frame como vista principal (True) u otro plano (False)."""

    def __init__(self, reference_frame: np.ndarray, threshold: float = 0.7,
                 switch_frames: int = 12, adapt_rate: float = 0.02):
        self.threshold = threshold
        self.switch_frames = switch_frames
        self.adapt_rate = adapt_rate
        self._ref = _thumbnail(reference_frame)
        self.is_main = True
        self.score = 1.0
        self._pending = 0  # frames consecutivos que contradicen el estado

    def update(self, frame: np.ndarray) -> bool:
        """Procesa un frame y devuelve el estado (con histéresis)."""
        thumb = _thumbnail(frame)
        self.score = _correlation(thumb, self._ref)
        frame_is_main = self.score >= self.threshold

        if frame_is_main == self.is_main:
            self._pending = 0
        else:
            self._pending += 1
            if self._pending >= self.switch_frames:
                self.is_main = frame_is_main
                self._pending = 0

        if self.is_main and frame_is_main:
            self._ref = ((1 - self.adapt_rate) * self._ref
                         + self.adapt_rate * thumb)

        return self.is_main


class SegmentRecorder:
    """Acumula los tramos (frame_inicio, frame_fin) de vista principal."""

    def __init__(self):
        self.segments = []
        self._start = None

    def update(self, frame_idx: int, is_main: bool) -> None:
        if is_main and self._start is None:
            self._start = frame_idx
        elif not is_main and self._start is not None:
            self.segments.append((self._start, frame_idx - 1))
            self._start = None

    def finalize(self, last_frame_idx: int) -> list:
        """Cierra el segmento abierto (si lo hay) y devuelve la lista."""
        if self._start is not None:
            self.segments.append((self._start, last_frame_idx))
            self._start = None
        return self.segments

    def save(self, path: Path, fps: float) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "fps": fps,
            "segments": [
                {"start_frame": s, "end_frame": e,
                 "start_s": round(s / fps, 2), "end_s": round(e / fps, 2)}
                for s, e in self.segments
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
