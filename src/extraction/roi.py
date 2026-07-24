"""
ROI de pista: definición interactiva, persistencia y filtrado de detecciones.

La cámara de las retransmisiones es fija, así que el polígono de pista se
define UNA vez por vídeo (o por torneo/plano) y se reutiliza. Las detecciones
cuyo punto de anclaje (los pies) cae fuera del polígono —público, banquillo,
recogepelotas— se descartan.
"""

import json
from pathlib import Path

import cv2
import numpy as np

# Ancho máximo de la ventana del selector; los clics se reescalan
# a coordenadas del frame original
_DISPLAY_MAX_WIDTH = 1280


def save_roi(path: Path, polygon: list) -> None:
    """Guarda el polígono [(x, y), ...] en coordenadas de píxel del vídeo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"polygon": [[int(x), int(y)] for x, y in polygon]}, f, indent=2)


def load_roi(path: Path) -> np.ndarray | None:
    """Carga el polígono como array (N, 2) float32, o None si no existe."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return np.array(data["polygon"], dtype=np.float32)


def point_in_roi(polygon: np.ndarray, x: float, y: float) -> bool:
    """True si el punto (x, y) cae dentro (o en el borde) del polígono."""
    return cv2.pointPolygonTest(polygon.astype(np.float32),
                                (float(x), float(y)), False) >= 0


def draw_roi(frame: np.ndarray, polygon: np.ndarray,
             color: tuple = (0, 200, 255)) -> np.ndarray:
    """Dibuja el contorno de la ROI sobre el frame."""
    pts = polygon.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=color,
                  thickness=2, lineType=cv2.LINE_AA)
    return frame


def select_roi_interactive(frame: np.ndarray) -> list | None:
    """Abre una ventana para marcar el polígono de pista con el ratón.

    Controles: click izq. = añadir punto | z = deshacer | ENTER = confirmar
    (mín. 3 puntos) | ESC = cancelar.

    Returns:
        Lista de (x, y) en coordenadas del frame original, o None si se cancela.
    """
    h, w = frame.shape[:2]
    scale = min(1.0, _DISPLAY_MAX_WIDTH / w)
    display_base = cv2.resize(frame, (int(w * scale), int(h * scale))) \
        if scale < 1.0 else frame.copy()

    points = []  # en coordenadas de la ventana (escaladas)
    window = "Definir ROI de pista"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)

    confirmed = False
    try:
        while True:
            disp = display_base.copy()

            for px, py in points:
                cv2.circle(disp, (px, py), 5, (0, 0, 255), -1, cv2.LINE_AA)
            if len(points) >= 2:
                cv2.polylines(disp, [np.array(points, np.int32)],
                              isClosed=len(points) >= 3, color=(0, 200, 255),
                              thickness=2, lineType=cv2.LINE_AA)

            cv2.putText(disp,
                        f"puntos: {len(points)} | click: anadir | z: deshacer"
                        " | ENTER: confirmar | ESC: cancelar",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, disp)

            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):  # ENTER
                if len(points) >= 3:
                    confirmed = True
                    break
            elif key == ord("z") and points:
                points.pop()
            elif key == 27:  # ESC
                break
    finally:
        cv2.destroyWindow(window)

    if not confirmed:
        return None
    # Reescalar los clics a coordenadas del frame original
    return [(x / scale, y / scale) for x, y in points]
