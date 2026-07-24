"""
Fase 2 — Extracción de secuencias de keypoints
===============================================
Para cada golpe etiquetado (data/labels/<video>.csv) extrae la ventana de
keypoints del jugador que lo ejecuta, con tracking para mantener su
identidad, y guarda las secuencias en data/keypoints/<video>.npz junto a un
manifiesto CSV con los metadatos.

Solo se procesan los tramos del vídeo que contienen golpes (ventanas
solapadas fusionadas), no el vídeo entero.

Uso:
    python scripts/extract_sequences.py --all
    python scripts/extract_sequences.py --video data/raw/video1.mp4
    python scripts/extract_sequences.py --all --model yolov8x-pose.pt --imgsz 1920
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.roi import load_roi, point_in_roi
from src.extraction.sequences import (build_sequence, merge_spans,
                                      resolve_positions,
                                      sample_source_indices)

MANIFEST_FIELDS = ["video", "seq_index", "clase", "jugador", "confianza",
                   "frame_impacto", "missing_ratio", "fps", "width", "height"]
# offsets donde intentar resolver al jugador si el impacto exacto falla
RESOLVE_OFFSETS = (0, 1, -1, 2, -2, 3, -3)


def reset_tracker(model: YOLO) -> None:
    """Reinicia ByteTrack entre tramos no contiguos del vídeo."""
    try:
        for tracker in model.predictor.trackers:
            tracker.reset()
    except AttributeError:
        pass  # aún no se ha hecho ninguna inferencia


def collect_detections(model: YOLO, cap, spans: list, roi, imgsz: int,
                       conf: float, total_frames: int, device) -> dict:
    """Corre YOLO+ByteTrack sobre los tramos y devuelve las detecciones.

    Returns:
        dict frame_idx -> lista de {"track_id", "anchor", "kps"} (solo
        detecciones con track confirmado y pies dentro de la ROI).
    """
    frame_store = {}
    n_frames = sum(e - s + 1 for s, e in spans)
    done = 0
    for start, end in spans:
        start = max(0, start)
        end = min(end, total_frames - 1)
        reset_tracker(model)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for idx in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                break
            # device explícito: sin él, ultralytics puede caer a CPU aunque
            # haya GPU (~5x más lento). quantize=16 (FP16) acelera en GPU.
            result = model.track(frame, persist=True, verbose=False,
                                 imgsz=imgsz, conf=conf, quantize=16,
                                 device=device)[0]
            dets = []
            if result.boxes.id is not None:
                ids = result.boxes.id.int().tolist()
                boxes = result.boxes.xyxy.cpu().numpy()
                kps = result.keypoints.data.cpu().numpy()
                for tid, box, kp in zip(ids, boxes, kps):
                    anchor = ((box[0] + box[2]) / 2.0, box[3])
                    if roi is not None and \
                            not point_in_roi(roi, anchor[0], anchor[1]):
                        continue
                    dets.append({"track_id": tid, "anchor": anchor,
                                 "kps": kp})
            frame_store[idx] = dets
            done += 1
            if done % 500 == 0:
                print(f"    ... {done}/{n_frames} frames analizados")
    return frame_store


def extract_video(video_path: Path, model: YOLO, cfg: dict,
                  imgsz: int, conf: float, out_dir: Path, device) -> None:
    stem = video_path.stem
    labels_path = Path("data/labels") / f"{stem}.csv"
    if not labels_path.exists():
        print(f"[WARN] {stem}: sin etiquetas ({labels_path}); se omite")
        return
    with open(labels_path, encoding="utf-8", newline="") as f:
        labels = list(csv.DictReader(f))
    if not labels:
        print(f"[WARN] {stem}: CSV de etiquetas vacío; se omite")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] {stem}: OpenCV no puede abrir el vídeo; se omite")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    roi = load_roi(Path("configs/roi") / f"{stem}.json")
    if roi is not None:
        y_mid = (roi[:, 1].min() + roi[:, 1].max()) / 2.0
        x_mid = (roi[:, 0].min() + roi[:, 0].max()) / 2.0
    else:
        print(f"[WARN] {stem}: sin ROI; no se filtra público y la "
              "resolución near/far usa el centro del frame")
        y_mid, x_mid = height / 2.0, width / 2.0

    seq_cfg = cfg["sequence"]
    target_fps = seq_cfg["target_fps"]
    pre, post = seq_cfg["pre_frames"], seq_cfg["post_frames"]
    max_missing = seq_cfg["max_missing_ratio"]

    # Ventana fuente de cada golpe -> tramos fusionados a procesar
    per_label_indices = []
    for row in labels:
        impact = int(row["frame_impacto"])
        indices = sample_source_indices(impact, fps, target_fps, pre, post)
        per_label_indices.append(indices)
    windows = [(min(ix) - 1, max(ix) + 1) for ix in per_label_indices]
    spans = merge_spans(windows)
    n_span_frames = sum(e - s + 1 for s, e in spans)
    print(f"[INFO] {stem}: {len(labels)} golpes, {len(spans)} tramos "
          f"({n_span_frames} frames a analizar de {total})")

    frame_store = collect_detections(model, cap, spans, roi, imgsz, conf,
                                     total, device)
    cap.release()

    sequences = []
    manifest = []
    skipped = Counter()
    for row, indices in zip(labels, per_label_indices):
        impact = int(row["frame_impacto"])
        # Resolver el jugador en el impacto (o frames adyacentes)
        track_id = None
        for off in RESOLVE_OFFSETS:
            dets = frame_store.get(impact + off, [])
            positions = resolve_positions(dets, y_mid, x_mid)
            if row["jugador"] in positions:
                track_id = positions[row["jugador"]]
                break
        if track_id is None:
            skipped["jugador_no_resuelto"] += 1
            continue

        track_frames = {
            idx: next((d["kps"] for d in frame_store.get(idx, [])
                       if d["track_id"] == track_id), None)
            for idx in indices
        }
        track_frames = {k: v for k, v in track_frames.items()
                        if v is not None}
        seq, missing_ratio = build_sequence(track_frames, indices)
        if missing_ratio > max_missing:
            skipped["demasiados_huecos"] += 1
            continue

        manifest.append({
            "video": video_path.name, "seq_index": len(sequences),
            "clase": row["clase"], "jugador": row["jugador"],
            "confianza": row["confianza"], "frame_impacto": impact,
            "missing_ratio": round(missing_ratio, 3),
            "fps": fps, "width": width, "height": height,
        })
        sequences.append(seq)

    if not sequences:
        print(f"[ERROR] {stem}: ninguna secuencia extraída "
              f"(descartes: {dict(skipped)})")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{stem}.npz"
    np.savez_compressed(npz_path,
                        sequences=np.stack(sequences).astype(np.float32))
    manifest_path = out_dir / f"{stem}_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)

    by_class = Counter(m["clase"] for m in manifest)
    print(f"[OK] {stem}: {len(sequences)}/{len(labels)} secuencias -> "
          f"{npz_path}")
    if skipped:
        print(f"     descartes: {dict(skipped)}")
    print(f"     por clase: {dict(by_class)}")


def main():
    parser = argparse.ArgumentParser(
        description="Extrae secuencias de keypoints de los golpes etiquetados")
    parser.add_argument("--video", type=Path, default=None,
                        help="Un vídeo concreto (p. ej. data/raw/video1.mp4)")
    parser.add_argument("--all", action="store_true",
                        help="Procesar todos los vídeos con CSV de etiquetas")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--model", default=None,
                        help="Override del modelo de pose del config")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Override de la resolución de inferencia")
    parser.add_argument("--conf", type=float, default=None,
                        help="Override del umbral de confianza")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/keypoints"))
    args = parser.parse_args()

    if not args.video and not args.all:
        sys.exit("[ERROR] Indica --video <ruta> o --all")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_name = args.model or cfg["pose"]["model"]
    imgsz = args.imgsz or cfg["pose"]["imgsz"]
    conf = args.conf or cfg["pose"]["conf_threshold"]

    # device: config o autodetección. Explícito porque ultralytics puede caer
    # a CPU aunque haya GPU (~5x más lento), como vimos en video11.
    device = cfg["pose"].get("device")
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"

    if args.all:
        videos = []
        for labels_csv in sorted(Path("data/labels").glob("*.csv")):
            video = Path("data/raw") / f"{labels_csv.stem}.mp4"
            if video.exists():
                videos.append(video)
            else:
                print(f"[WARN] {labels_csv.name} sin vídeo en data/raw; "
                      "se omite")
    else:
        videos = [args.video]

    print(f"[INFO] Modelo {model_name} @ imgsz={imgsz}, conf={conf}, "
          f"device={device} — {len(videos)} vídeo(s)")
    model = YOLO(model_name)
    model.to("cuda" if device == 0 else device)
    for video in videos:
        extract_video(video, model, cfg, imgsz, conf, args.out_dir, device)


if __name__ == "__main__":
    main()
