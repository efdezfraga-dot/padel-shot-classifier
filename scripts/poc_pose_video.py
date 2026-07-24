"""
Prueba de concepto — Fase 0
============================
Carga un vídeo local, aplica YOLOv8-Pose (multi-persona, ideal para los 4
jugadores de pádel) y genera un vídeo de salida con los esqueletos dibujados.

Uso:
    python scripts/poc_pose_video.py --video data/raw/mi_partido.mp4
    python scripts/poc_pose_video.py --video data/raw/mi_partido.mp4 --show --model yolov8s-pose.pt

La primera ejecución descarga automáticamente los pesos preentrenados (~6 MB).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Permite importar src/ ejecutando el script desde la raíz del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.drawing import draw_skeleton
from src.extraction.roi import (draw_roi, load_roi, point_in_roi, save_roi,
                                select_roi_interactive)
from src.extraction.scene_filter import SceneFilter, SegmentRecorder


def read_frame(video_path: Path, index: int = 0) -> np.ndarray:
    """Lee un frame concreto del vídeo (para referencia de ROI/plano)."""
    cap = cv2.VideoCapture(str(video_path))
    if index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"[ERROR] No se puede leer el frame {index} de {video_path}")
    return frame


def process_video(video_path: Path, model_name: str, output_dir: Path,
                  conf: float, show: bool,
                  roi_polygon: np.ndarray | None = None,
                  scene_filter: SceneFilter | None = None,
                  imgsz: int = 1280) -> Path:
    """Ejecuta pose estimation sobre el vídeo y escribe la versión anotada."""
    if not video_path.exists():
        sys.exit(f"[ERROR] No existe el vídeo: {video_path}")

    print(f"[INFO] Cargando modelo {model_name} (se descarga si es la primera vez)...")
    model = YOLO(model_name)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] OpenCV no puede abrir el vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Vídeo: {width}x{height} @ {fps:.1f} fps, {total} frames")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{video_path.stem}_pose.mp4"
    writer = cv2.VideoWriter(str(out_path),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    recorder = SegmentRecorder()
    n_main_frames = 0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Filtro de plano: los frames de repeticiones/primeros planos
            # no pasan por YOLO (ahorra GPU y evita esqueletos inválidos)
            is_main = True
            if scene_filter is not None:
                is_main = scene_filter.update(frame)
                recorder.update(frame_idx, is_main)
                if is_main:
                    n_main_frames += 1

            n_players = 0
            n_outside = 0
            if is_main:
                # verbose=False para no inundar la consola frame a frame
                results = model.predict(frame, conf=conf, verbose=False,
                                        imgsz=imgsz)
                result = results[0]

                if roi_polygon is not None:
                    frame = draw_roi(frame, roi_polygon)

                if result.keypoints is not None \
                        and result.keypoints.data.numel() > 0:
                    # (n_personas, 17, 3) — esto mismo es lo que guardaremos
                    # como secuencias .npy en la Fase 2
                    kps = result.keypoints.data.cpu().numpy()
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for person_kps, box in zip(kps, boxes):
                        # Anclaje en el centro-inferior del bbox (los pies):
                        # un jugador siempre pisa dentro de la pista
                        anchor_x = (box[0] + box[2]) / 2
                        anchor_y = box[3]
                        if roi_polygon is not None and \
                                not point_in_roi(roi_polygon,
                                                 anchor_x, anchor_y):
                            n_outside += 1
                            continue
                        n_players += 1
                        frame = draw_skeleton(frame, person_kps)

            # Indicador de plano + contadores
            if scene_filter is None:
                status = f"jugadores: {n_players} | fuera ROI: {n_outside}"
                color = (255, 255, 255)
            elif is_main:
                status = (f"VISTA PRINCIPAL | jugadores: {n_players}"
                          f" | fuera ROI: {n_outside}"
                          f" | corr: {scene_filter.score:.2f}")
                color = (0, 255, 0)
            else:
                status = (f"OTRO PLANO - sin analisis"
                          f" | corr: {scene_filter.score:.2f}")
                color = (0, 0, 255)
            cv2.putText(frame, f"frame {frame_idx} | {status}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        color, 2, cv2.LINE_AA)

            writer.write(frame)

            if show:
                cv2.imshow("Padel Pose PoC (q para salir)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Interrumpido por el usuario.")
                    break

            frame_idx += 1
            if frame_idx % 100 == 0:
                pct = 100 * frame_idx / total if total > 0 else 0
                print(f"[INFO] Procesados {frame_idx}/{total} frames ({pct:.0f}%)")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"[OK] Vídeo anotado guardado en: {out_path}")

    if scene_filter is not None and frame_idx > 0:
        recorder.finalize(frame_idx - 1)
        seg_path = Path("configs/segments") / f"{video_path.stem}.json"
        recorder.save(seg_path, fps)
        pct = 100 * n_main_frames / frame_idx
        print(f"[OK] {len(recorder.segments)} segmento(s) de vista principal "
              f"({pct:.0f}% de los frames) guardados en {seg_path}")

    return out_path


def resolve_roi(video_path: Path, roi_file: Path | None,
                force_select: bool, disable: bool) -> np.ndarray | None:
    """Devuelve el polígono de ROI: lo carga si existe, o abre el selector.

    El polígono se guarda por vídeo en configs/roi/<nombre>.json; como la
    cámara de retransmisión es fija, solo hay que marcarlo una vez.
    """
    if disable:
        return None

    roi_path = roi_file or Path("configs/roi") / f"{video_path.stem}.json"
    if not force_select:
        polygon = load_roi(roi_path)
        if polygon is not None:
            print(f"[INFO] ROI cargada de {roi_path}")
            return polygon

    first_frame = read_frame(video_path)

    print("[INFO] Marca el polígono de la pista sobre el primer frame "
          "(click: punto | z: deshacer | ENTER: confirmar | ESC: omitir)")
    polygon = select_roi_interactive(first_frame)
    if polygon is None:
        print("[WARN] ROI no definida: se procesará SIN filtro de pista.")
        return None

    save_roi(roi_path, polygon)
    print(f"[OK] ROI guardada en {roi_path}")
    return np.array(polygon, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="PoC: dibuja esqueletos YOLOv8-Pose sobre un vídeo de pádel")
    parser.add_argument("--video", type=Path, required=True,
                        help="Ruta al vídeo de entrada (p. ej. data/raw/partido.mp4)")
    parser.add_argument("--model", default="yolov8n-pose.pt",
                        help="Pesos de pose: yolov8n-pose.pt (rápido) | "
                             "yolov8s-pose.pt | yolov8m-pose.pt (más preciso)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Umbral de confianza de detección de persona")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Resolución de inferencia. Subir a 1920 mejora "
                             "la detección de jugadores del fondo (más lento)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Carpeta donde guardar el vídeo anotado")
    parser.add_argument("--show", action="store_true",
                        help="Mostrar el vídeo en una ventana mientras se procesa")
    parser.add_argument("--roi-file", type=Path, default=None,
                        help="Ruta al JSON de ROI (por defecto configs/roi/<video>.json)")
    parser.add_argument("--select-roi", action="store_true",
                        help="Forzar redefinir la ROI aunque ya exista guardada")
    parser.add_argument("--no-roi", action="store_true",
                        help="Desactivar el filtro de ROI")
    parser.add_argument("--no-scene-filter", action="store_true",
                        help="Desactivar el filtro de plano "
                             "(analizar todos los frames)")
    parser.add_argument("--scene-threshold", type=float, default=0.7,
                        help="Umbral de correlación para considerar "
                             "vista principal (0-1)")
    parser.add_argument("--scene-ref-frame", type=int, default=0,
                        help="Índice de un frame que muestre la vista "
                             "principal (referencia del filtro de plano)")
    args = parser.parse_args()

    roi_polygon = resolve_roi(args.video, args.roi_file,
                              args.select_roi, args.no_roi)

    scene_filter = None
    if not args.no_scene_filter:
        ref_frame = read_frame(args.video, args.scene_ref_frame)
        scene_filter = SceneFilter(ref_frame, threshold=args.scene_threshold)

    process_video(args.video, args.model, args.output_dir, args.conf,
                  args.show, roi_polygon, scene_filter, args.imgsz)


if __name__ == "__main__":
    main()
