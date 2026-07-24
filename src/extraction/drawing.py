"""Dibujo del esqueleto COCO-17 sobre frames (PoC y auditoría)."""

import cv2
import numpy as np

# Esqueleto COCO-17: pares de keypoints que forman los "huesos"
# Índices: 0-nariz, 1/2-ojos, 3/4-orejas, 5/6-hombros, 7/8-codos,
#          9/10-muñecas, 11/12-caderas, 13/14-rodillas, 15/16-tobillos
COCO_SKELETON = [
    (5, 7), (7, 9),        # brazo izquierdo
    (6, 8), (8, 10),       # brazo derecho
    (5, 6),                # hombros
    (5, 11), (6, 12),      # torso
    (11, 12),              # caderas
    (11, 13), (13, 15),    # pierna izquierda
    (12, 14), (14, 16),    # pierna derecha
    (0, 5), (0, 6),        # cabeza-hombros
]

# Colores BGR por grupo de extremidad para leer el esqueleto de un vistazo
BONE_COLORS = {
    "brazo_izq": (0, 255, 255),   # amarillo
    "brazo_der": (0, 165, 255),   # naranja
    "torso": (0, 255, 0),         # verde
    "pierna_izq": (255, 255, 0),  # cian
    "pierna_der": (255, 0, 255),  # magenta
    "cabeza": (255, 255, 255),    # blanco
}
BONE_GROUP = (
    ["brazo_izq"] * 2 + ["brazo_der"] * 2 + ["torso"] * 4
    + ["pierna_izq"] * 2 + ["pierna_der"] * 2 + ["cabeza"] * 2
)


def draw_skeleton(frame: np.ndarray, keypoints: np.ndarray,
                  conf_threshold: float = 0.5) -> np.ndarray:
    """Dibuja el esqueleto de UNA persona sobre el frame.

    Args:
        frame: imagen BGR.
        keypoints: array (17, 3) con (x, y, confianza) por keypoint.
        conf_threshold: keypoints por debajo no se dibujan (usar ~0 para
            visualizar también frames interpolados, que llevan conf 0).
    """
    for (i, j), group in zip(COCO_SKELETON, BONE_GROUP):
        xi, yi, ci = keypoints[i]
        xj, yj, cj = keypoints[j]
        if ci < conf_threshold or cj < conf_threshold:
            continue
        cv2.line(frame, (int(xi), int(yi)), (int(xj), int(yj)),
                 BONE_COLORS[group], 2, cv2.LINE_AA)

    for x, y, conf in keypoints:
        if conf < conf_threshold:
            continue
        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1, cv2.LINE_AA)

    return frame
