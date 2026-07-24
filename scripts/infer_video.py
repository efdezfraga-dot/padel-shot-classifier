"""
Fase 5 — Inferencia sobre vídeo completo
=========================================
Detecta y clasifica los golpes de un vídeo de principio a fin:

  1. Pose + tracking sobre la vista principal, filtrado por ROI.
  2. Agrupación por SLOT (near/far × left/right) — identidad por posición,
     robusta a la fragmentación de ByteTrack.
  3. Detección del momento de golpeo con el detector APRENDIDO (ImpactNet):
     pico de probabilidad de impacto, no una heurística de velocidad.
  4. Clasificación de la ventana alrededor de cada impacto con el modelo
     entrenado (misma normalización que en entrenamiento).
  5. Vídeo con overlay (esqueletos + golpe + confianza) y CSV de detecciones.

Uso:
    python scripts/infer_video.py --video data/raw/video6.mp4
    python scripts/infer_video.py --video data/raw/video6.mp4 --impact-thr 0.85
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.drawing import draw_skeleton
from src.extraction.roi import draw_roi, load_roi
from src.extraction.scene_filter import SceneFilter
from src.extraction.sequences import build_sequence, sample_source_indices
from src.inference.classifier import ShotClassifier
from src.inference.impact_detector import ImpactDetector
from src.inference.pipeline import (build_slot_store, collect_detections,
                                    densify_track, read_frame)
from src.utils import hard_exit

MIN_TRACK_FRAMES = 15
SLOTS = ("near_left", "near_right", "far_left", "far_right")


def main():
    parser = argparse.ArgumentParser(description="Inferencia sobre vídeo completo")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("models/checkpoints/lstm_final_best.pth"),
                        help="Clasificador de golpes")
    parser.add_argument("--impact-checkpoint", type=Path,
                        default=Path("models/checkpoints/impact_net.pth"),
                        help="Detector de impacto aprendido")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--impact-thr", type=float, default=0.8,
                        help="Umbral de probabilidad de impacto")
    parser.add_argument("--conf-threshold", type=float, default=0.5,
                        help="Confianza mínima del clasificador para mostrar")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--no-roi", action="store_true")
    parser.add_argument("--no-scene-filter", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--show", action="store_true",
                        help="Reproducir el vídeo anotado en vivo mientras se "
                             "renderiza (q para salir)")
    args = parser.parse_args()

    for p in (args.video, args.checkpoint, args.impact_checkpoint):
        if not p.exists():
            sys.exit(f"[ERROR] No existe: {p}")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seq_cfg = cfg["sequence"]
    target_fps = seq_cfg["target_fps"]
    pre, post = seq_cfg["pre_frames"], seq_cfg["post_frames"]
    max_missing = seq_cfg["max_missing_ratio"]
    imgsz = args.imgsz or cfg["pose"]["imgsz"]
    pose_conf = cfg["pose"]["conf_threshold"]
    distance = max(1, int(round(target_fps * 0.6)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stem = args.video.stem
    print(f"[INFO] Dispositivo: {device} | vídeo: {stem}")

    clf = ShotClassifier(args.checkpoint, device)
    detector = ImpactDetector(args.impact_checkpoint, device, target_fps)
    print(f"[INFO] Clasificador: {clf.arch}, {len(clf.classes)} clases | "
          f"detector: ventana {detector.window}, vel={detector.use_velocity}")

    roi = None if args.no_roi else load_roi(
        Path("configs/roi") / f"{stem}.json")
    if roi is None:
        sys.exit(f"[ERROR] Falta ROI (configs/roi/{stem}.json): los slots "
                 "la necesitan. Genérala con poc_pose_video.py --select-roi")
    y_mid = (roi[:, 1].min() + roi[:, 1].max()) / 2.0
    x_mid = (roi[:, 0].min() + roi[:, 0].max()) / 2.0

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    scene_filter = None if args.no_scene_filter else SceneFilter(
        read_frame(args.video))

    # --- 1-2. Pose + tracking -> slots ---
    print("[INFO] Pose + tracking...")
    frame_store, anchors, _, _ = collect_detections(
        model=_yolo(cfg, device), video_path=args.video, roi=roi, imgsz=imgsz,
        conf=pose_conf, device=device, scene_filter=scene_filter,
        max_frames=args.max_frames)
    slot_store, slot_anchors = build_slot_store(frame_store, anchors, y_mid,
                                                x_mid)

    # --- 3-4. Detección de golpeo (aprendida) + clasificación, por slot ---
    print("[INFO] Detectando golpes y clasificando...")
    detections = []  # (frame, slot, clase, conf, prob_impacto)
    for slot in SLOTS:
        frames = [f for f in slot_store if slot in slot_store[f]]
        if len(frames) < MIN_TRACK_FRAMES:
            continue
        start, dense_seq, track_frames = densify_track(slot_store, slot)
        impacts = detector.detect(dense_seq, start, fps,
                                  thr=args.impact_thr, distance=distance)
        for impact_frame, prob in impacts:
            indices = sample_source_indices(impact_frame, fps, target_fps,
                                            pre, post)
            seq, missing = build_sequence(track_frames, indices)
            if missing > max_missing:
                continue
            clase, conf = clf.classify(seq)
            if conf >= args.conf_threshold:
                detections.append((impact_frame, slot, clase, conf, prob))

    detections.sort()
    print(f"[INFO] {len(detections)} golpes detectados "
          f"(impacto >= {args.impact_thr}, conf >= {args.conf_threshold})")

    # --- 5. Render + CSV ---
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_video = args.output_dir / f"{stem}_shots.mp4"
    writer = cv2.VideoWriter(str(out_video),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    display_frames = int(round(fps))
    events = defaultdict(list)
    for impact_frame, slot, clase, conf, _ in detections:
        text = f"{clase} {conf:.2f} [{slot}]"
        for f in range(impact_frame, impact_frame + display_frames):
            events[f].append((slot, text))

    if args.show:
        print("[INFO] Renderizando + reproduciendo en vivo (q para salir)...")
    else:
        print("[INFO] Renderizando vídeo con overlay...")
    win = "Padel — deteccion de golpes"
    delay = max(1, int(round(1000 / fps)))  # reproducción a ritmo real
    disp_scale = min(1.0, 1280 / width)
    cap = cv2.VideoCapture(str(args.video))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and idx >= args.max_frames):
            break
        draw_roi(frame, roi)
        for slot, kp in slot_store.get(idx, {}).items():
            draw_skeleton(frame, kp, conf_threshold=0.3)
        for slot, text in events.get(idx, []):
            anchor = slot_anchors.get(idx, {}).get(slot)
            if anchor is None:
                continue
            x, y = int(anchor[0]), int(anchor[1])
            cv2.putText(frame, text, (max(0, x - 120), max(30, y - 200)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                        cv2.LINE_AA)
        writer.write(frame)
        if args.show:
            disp = (cv2.resize(frame, None, fx=disp_scale, fy=disp_scale)
                    if disp_scale < 1.0 else frame)
            cv2.imshow(win, disp)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                print("[INFO] Reproducción interrumpida por el usuario.")
                break
        idx += 1
    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    out_csv = args.output_dir / f"{stem}_shots.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "segundo", "posicion", "clase", "confianza",
                    "prob_impacto"])
        for impact_frame, slot, clase, conf, prob in detections:
            w.writerow([impact_frame, round(impact_frame / fps, 2), slot,
                        clase, round(conf, 3), round(prob, 3)])

    print(f"[OK] Vídeo: {out_video}")
    print(f"[OK] Detecciones: {out_csv}")
    hard_exit(0)


def _yolo(cfg, device):
    from ultralytics import YOLO
    model = YOLO(cfg["pose"]["model"])
    model.to("cuda" if device.type == "cuda" else "cpu")
    return model


if __name__ == "__main__":
    main()
