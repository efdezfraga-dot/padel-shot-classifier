"""
Fase 2 — utilidades de extracción de secuencias de keypoints.

Decisiones de diseño (ver README / conversaciones de diseño):
- La ventana se ancla al FRAME DE IMPACTO etiquetado: [-pre_frames, +post_frames]
  a target_fps. El remuestreo (p. ej. vídeo a 30 fps -> dataset a 25) se hace
  eligiendo el frame fuente más cercano a cada instante muestreado.
- Las secuencias se guardan en PÍXELES CRUDOS (x, y, conf) + metadatos;
  la normalización (centrado en cadera, escala por torso) se aplica en el
  Dataset (Fase 3) para poder cambiarla sin re-extraer.
- La posición del jugador (near_left, ...) se resuelve en el frame de
  impacto, igual que en la guía de anotación: near/far por la y de los pies,
  left/right por la x. Con las 4 detecciones presentes el emparejamiento por
  y es inequívoco; con menos se recurre al centro de la ROI.
"""

import numpy as np

NUM_KEYPOINTS = 17


def sample_source_indices(impact_frame: int, source_fps: float,
                          target_fps: float, pre_frames: int,
                          post_frames: int) -> list:
    """Índices del vídeo fuente para una ventana anclada al impacto.

    La ventana se define en frames a `target_fps`; cada instante se mapea al
    frame fuente más cercano (así un vídeo a 30 fps queda remuestreado a 25
    sin recodificar nada).
    """
    step = source_fps / target_fps
    ks = np.arange(-pre_frames, post_frames + 1)
    return [int(round(impact_frame + k * step)) for k in ks]


def merge_spans(windows: list, gap: int = 5) -> list:
    """Une ventanas [ini, fin] solapadas o casi contiguas.

    Los golpes de un mismo peloteo distan ~2 s, así que sus ventanas se
    solapan; procesarlas como un único tramo secuencial evita re-decodificar
    frames y mantiene la continuidad del tracking dentro del peloteo.
    """
    spans = []
    for start, end in sorted(windows):
        if spans and start <= spans[-1][1] + gap:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return [(s, e) for s, e in spans]


def resolve_positions(detections: list, y_mid: float, x_mid: float) -> dict:
    """Mapea posiciones (near_left, ...) -> track_id para UN frame.

    `detections`: lista de dicts con "track_id" y "anchor" (x, y de los pies).

    Con exactamente 4 detecciones, los 2 anclajes más bajos en la imagen son
    el lado cercano (inequívoco incluso con jugadores pegados a la red).
    Con menos, se separa near/far por el centro vertical de la ROI (menos
    fiable si alguien está justo en la red).
    """
    if len(detections) == 4:
        by_y = sorted(detections, key=lambda d: d["anchor"][1])
        far, near = by_y[:2], by_y[2:]
    else:
        near = [d for d in detections if d["anchor"][1] > y_mid]
        far = [d for d in detections if d["anchor"][1] <= y_mid]

    positions = {}
    for group, prefix in ((near, "near"), (far, "far")):
        group = sorted(group, key=lambda d: d["anchor"][0])
        if not group:
            continue
        if len(group) == 1:
            side = "left" if group[0]["anchor"][0] < x_mid else "right"
            positions[f"{prefix}_{side}"] = group[0]["track_id"]
        else:
            # con 3+ en un grupo (detección espuria) tomamos los extremos
            positions[f"{prefix}_left"] = group[0]["track_id"]
            positions[f"{prefix}_right"] = group[-1]["track_id"]
    return positions


def build_sequence(track_frames: dict, indices: list) -> tuple:
    """Construye la secuencia (T, 17, 3) de un track sobre los índices dados.

    `track_frames`: dict frame_fuente -> keypoints (17, 3) del track.
    Los frames sin detección se interpolan linealmente (extremos: se extiende
    el valor más cercano) y su canal de confianza se pone a 0 para que el
    modelo sepa que son inventados.

    Returns:
        (secuencia float32 (T, 17, 3), fracción de frames que faltaban)
    """
    T = len(indices)
    seq = np.full((T, NUM_KEYPOINTS, 3), np.nan, dtype=np.float32)
    for i, idx in enumerate(indices):
        kp = track_frames.get(idx)
        if kp is not None:
            seq[i] = kp

    missing = np.isnan(seq[:, 0, 0])
    ratio = float(missing.mean())
    if missing.all():
        return seq, 1.0

    t = np.arange(T, dtype=np.float32)
    valid = ~missing
    for j in range(NUM_KEYPOINTS):
        for c in range(2):  # x, y
            seq[:, j, c] = np.interp(t, t[valid], seq[valid, j, c])
    seq[missing, :, 2] = 0.0  # confianza 0 en frames interpolados

    return seq, ratio
