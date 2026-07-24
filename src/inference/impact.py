"""
Detección del momento de golpeo (Fase 5).

En inferencia no sabemos dónde está el impacto, así que lo detectamos: el
golpe coincide con un pico de velocidad de la muñeca. Para cada track de
jugador se calcula la velocidad de ambas muñecas (en unidades de torso, para
que sea comparable entre near y far) y se buscan máximos locales por encima
de un umbral, con un periodo refractario que evita disparar varias veces en
el mismo swing.

El resultado —frames de impacto por track— alimenta la misma extracción de
ventana (pre/post frames) que se usó en entrenamiento.
"""

import numpy as np
from scipy.signal import find_peaks as _scipy_find_peaks

L_WRIST, R_WRIST = 9, 10
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12


def wrist_speed_series(seq: np.ndarray) -> np.ndarray:
    """Velocidad de muñeca (máx de las dos) por frame, en torsos/frame.

    seq: (T, 17, 3) del track, ya densificado (sin huecos). Devuelve (T,)
    con speed[0]=0.
    """
    xy = seq[..., :2].astype(np.float32)
    shoulder = (xy[:, L_SHOULDER] + xy[:, R_SHOULDER]) / 2.0
    hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2.0
    torso = np.linalg.norm(shoulder - hip, axis=1)
    scale = float(np.median(torso[torso > 1e-3])) if (torso > 1e-3).any() else 1.0
    scale = max(scale, 1e-3)

    speed = np.zeros(len(xy), dtype=np.float32)
    for wrist in (L_WRIST, R_WRIST):
        d = np.linalg.norm(np.diff(xy[:, wrist], axis=0), axis=1) / scale
        speed[1:] = np.maximum(speed[1:], d)
    return speed


def find_peaks(speed: np.ndarray, min_speed: float, refractory: int,
               prominence: float | None = None) -> list:
    """Picos de `speed` con altura >= min_speed, separación >= refractory y
    (opcional) prominencia >= prominence.

    La prominencia mide cuánto sobresale un pico respecto a los valles que lo
    rodean: filtra ondulaciones pequeñas (recuperación de muñeca, ajustes) y
    deja solo los swings marcados. `distance` de scipy conserva el pico más
    alto dentro de la ventana refractaria de forma nativa.
    """
    peaks, _ = _scipy_find_peaks(speed, height=min_speed,
                                 distance=max(1, refractory),
                                 prominence=prominence)
    return list(peaks)


def detect_impacts(seq: np.ndarray, start_frame: int, min_speed: float = 0.30,
                   refractory: int = 12,
                   prominence: float | None = None) -> list:
    """Frames de impacto (índices del vídeo) para un track densificado.

    seq: (T, 17, 3) del track sobre [start_frame, start_frame+T-1].
    """
    speed = wrist_speed_series(seq)
    peaks = find_peaks(speed, min_speed, refractory, prominence)
    return [(start_frame + t, float(speed[t])) for t in peaks]
