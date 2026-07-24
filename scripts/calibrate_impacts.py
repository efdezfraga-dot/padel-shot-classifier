"""
Calibración de la detección de golpeo contra las etiquetas (Fase 5)
====================================================================
Mide precisión/recall de la DETECCIÓN de impactos (no la clasificación)
comparando los golpes detectados con los frames de impacto etiquetados
(data/labels/<video>.csv). Barre una rejilla de (min_speed, refractory) y
reporta la combinación con mejor F1, para fijar los umbrales por evidencia
en vez de a ojo.

La pose+tracking se corre UNA vez; el barrido de parámetros es barato.

Uso:
    python scripts/calibrate_impacts.py --video data/raw/video6.mp4
    python scripts/calibrate_impacts.py --video data/raw/video6.mp4 --max-frames 9000
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.roi import load_roi
from src.extraction.scene_filter import SceneFilter
from src.inference.impact import detect_impacts
from src.inference.pipeline import (build_slot_store, collect_detections,
                                    densify_track, load_detections_cache,
                                    read_frame, save_detections_cache)
from src.utils import hard_exit

MIN_TRACK_FRAMES = 15
MIN_SPEEDS = [0.30, 0.45]
REFRACTORIES = [20, 30]
PROMINENCES = [0.0, 0.15, 0.25, 0.35, 0.50, 0.70]  # 0.0 = sin filtro


def load_labeled_frames(video_stem: str) -> list:
    path = Path("data/labels") / f"{video_stem}.csv"
    if not path.exists():
        sys.exit(f"[ERROR] No hay etiquetas en {path}")
    with open(path, encoding="utf-8", newline="") as f:
        return sorted(int(r["frame_impacto"]) for r in csv.DictReader(f))


def match(detected: list, labeled: list, tol: int) -> tuple:
    """Emparejamiento greedy 1-a-1 por cercanía. Devuelve (TP, FP, FN)."""
    detected = sorted(detected)
    used = [False] * len(detected)
    tp = 0
    for lab in labeled:
        best, best_d = -1, tol + 1
        for i, det in enumerate(detected):
            if used[i]:
                continue
            d = abs(det - lab)
            if d <= tol and d < best_d:
                best, best_d = i, d
        if best >= 0:
            used[best] = True
            tp += 1
    fp = used.count(False)
    fn = len(labeled) - tp
    return tp, fp, fn


def detect_all(dense_tracks: list, min_speed: float, refractory: int,
               prominence: float) -> list:
    """Todos los frames de impacto detectados (todos los tracks) con estos params."""
    prom = prominence if prominence > 0 else None
    frames = []
    for start, seq in dense_tracks:
        frames += [f for f, _ in detect_impacts(seq, start, min_speed,
                                                refractory, prom)]
    return frames


def main():
    parser = argparse.ArgumentParser(description="Calibra la detección de golpeo")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--tol", type=int, default=6,
                        help="Tolerancia de emparejamiento en frames (±)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--no-roi", action="store_true")
    parser.add_argument("--no-scene-filter", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignorar la caché de detecciones y recalcular")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    imgsz = args.imgsz or cfg["pose"]["imgsz"]
    pose_conf = cfg["pose"]["conf_threshold"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stem = args.video.stem

    roi = None if args.no_roi else load_roi(Path("configs/roi") / f"{stem}.json")
    if roi is None:
        sys.exit("[ERROR] La identidad por slot necesita ROI; falta "
                 f"configs/roi/{stem}.json")
    y_mid = (roi[:, 1].min() + roi[:, 1].max()) / 2.0
    x_mid = (roi[:, 0].min() + roi[:, 0].max()) / 2.0

    # Caché de detecciones: pose+track es lo caro; se hace una vez por
    # (vídeo, max_frames, imgsz) y se reutiliza al iterar la calibración.
    cache_path = (Path("outputs/cache") /
                  f"{stem}_mf{args.max_frames or 'all'}_sz{imgsz}.pkl")
    cached = None if args.no_cache else load_detections_cache(cache_path)
    if cached is not None:
        frame_store, anchors, main_frames = cached
        print(f"[INFO] Detecciones cargadas de caché: {cache_path}")
    else:
        scene_filter = None if args.no_scene_filter else SceneFilter(
            read_frame(args.video))
        from ultralytics import YOLO
        model = YOLO(cfg["pose"]["model"])
        model.to("cuda" if device.type == "cuda" else "cpu")
        print(f"[INFO] Pose+tracking sobre {stem} (una vez)...")
        frame_store, anchors, main_frames, _ = collect_detections(
            model, args.video, roi, imgsz, pose_conf, device, scene_filter,
            args.max_frames)
        save_detections_cache(cache_path, frame_store, anchors, main_frames)
        print(f"[INFO] Detecciones cacheadas en {cache_path}")

    n_tracks = len({t for f in frame_store for t in frame_store[f]})

    # Re-agrupar por SLOT (evita la fragmentación de ByteTrack)
    slot_store, _ = build_slot_store(frame_store, anchors, y_mid, x_mid)
    dense_tracks = []
    for slot in ("near_left", "near_right", "far_left", "far_right"):
        if sum(slot in slot_store[f] for f in slot_store) < MIN_TRACK_FRAMES:
            continue
        start, seq, _ = densify_track(slot_store, slot)
        dense_tracks.append((start, seq))

    # Etiquetas dentro del rango procesado y en vista principal
    labeled = [f for f in load_labeled_frames(stem)
               if f in main_frames and (not args.max_frames
                                        or f < args.max_frames)]
    print(f"[INFO] {len(labeled)} impactos etiquetados | "
          f"ByteTrack: {n_tracks} IDs -> slots: {len(dense_tracks)}")
    if not labeled:
        sys.exit("[ERROR] No hay etiquetas en el rango; amplía --max-frames")

    print(f"\n{'min_spd':>8} {'refract':>8} {'promin':>7} {'detect':>7} "
          f"{'TP':>4} {'FP':>4} {'FN':>4} {'prec':>6} {'recall':>7} {'F1':>6}")
    print("-" * 74)
    best = None
    for ms in MIN_SPEEDS:
        for rf in REFRACTORIES:
            for pr in PROMINENCES:
                det = detect_all(dense_tracks, ms, rf, pr)
                tp, fp, fn = match(det, labeled, args.tol)
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                print(f"{ms:>8.2f} {rf:>8} {pr:>7.2f} {len(det):>7} {tp:>4} "
                      f"{fp:>4} {fn:>4} {prec:>6.3f} {rec:>7.3f} {f1:>6.3f}")
                if best is None or f1 > best[0]:
                    best = (f1, ms, rf, pr, prec, rec)
    print("-" * 74)
    print(f"[MEJOR] F1={best[0]:.3f} con --min-speed {best[1]} "
          f"--refractory {best[2]} --prominence {best[3]} "
          f"(prec {best[4]:.3f}, recall {best[5]:.3f})")
    hard_exit(0)


if __name__ == "__main__":
    main()
