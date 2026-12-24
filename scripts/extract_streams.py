"""
Extracción de streams continuos para el detector de impacto aprendido
=====================================================================
A diferencia de extract_sequences.py (que recorta una ventana centrada en
cada impacto), esto guarda tramos CONTINUOS de pose por slot, con TODOS los
frames de impacto marcados. Sirve para entrenar un detector que aprende a
localizar el impacto, no a asumir que está en el centro.

Salida: data/streams/<video>.pkl -> lista de segmentos
    {slot, fps_orig, seq (L,17,3) a target_fps, impacts: [offsets]}

Uso:
    python scripts/extract_streams.py --all
    python scripts/extract_streams.py --video data/raw/video6.mp4
"""

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.roi import load_roi
from src.extraction.sequences import build_sequence, merge_spans
from src.inference.pipeline import (build_slot_store, collect_detections,
                                    resample_to_fps)

CONTEXT = 45  # frames (a fps original) de contexto alrededor de cada golpe


def load_labels(stem):
    """Devuelve lista de (frame_impacto, slot). Solo posiciones válidas."""
    path = Path("data/labels") / f"{stem}.csv"
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["frame_impacto"]), r["jugador"]))
    return rows


def resample_segment(seq, impacts_abs, start, fps, target_fps):
    """Remuestrea un tramo denso (nativo) a target_fps y mapea los impactos.

    seq: (N,17,3) sobre frames [start, start+N-1]. impacts_abs: frames de
    impacto absolutos dentro del tramo. Devuelve (seq_rs, impact_offsets_rs).
    """
    seq_rs, idxs = resample_to_fps(seq, fps, target_fps)
    offsets = [int(np.argmin(np.abs(idxs - (imp - start))))
               for imp in impacts_abs]
    return seq_rs, sorted(set(offsets))


def extract_video(video_path, model, cfg, imgsz, conf, device, out_dir):
    stem = video_path.stem
    labels = load_labels(stem)
    if not labels:
        print(f"[WARN] {stem}: sin etiquetas; se omite")
        return
    roi = load_roi(Path("configs/roi") / f"{stem}.json")
    if roi is None:
        print(f"[WARN] {stem}: sin ROI; se omite (slots necesitan ROI)")
        return
    y_mid = (roi[:, 1].min() + roi[:, 1].max()) / 2.0
    x_mid = (roi[:, 0].min() + roi[:, 0].max()) / 2.0

    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    target_fps = cfg["sequence"]["target_fps"]

    # tramos = uniones de [impacto-CONTEXT, impacto+CONTEXT]
    windows = [(f - CONTEXT, f + CONTEXT) for f, _ in labels]
    spans = merge_spans(windows, gap=10)
    print(f"[INFO] {stem}: {len(labels)} golpes, {len(spans)} tramos")

    frame_store, anchors, _, _ = collect_detections(
        model, video_path, roi, imgsz, conf, device, None, spans=spans)
    slot_store, _ = build_slot_store(frame_store, anchors, y_mid, x_mid)

    # impactos por slot
    imp_by_slot = {}
    for f, slot in labels:
        imp_by_slot.setdefault(slot, []).append(f)

    segments = []
    for start, end in spans:
        indices = list(range(start, end + 1))
        for slot in ("near_left", "near_right", "far_left", "far_right"):
            track_frames = {i: slot_store[i][slot] for i in indices
                            if slot in slot_store.get(i, {})}
            if len(track_frames) < CONTEXT:
                continue
            seq, missing = build_sequence(track_frames, indices)
            if missing > cfg["sequence"]["max_missing_ratio"]:
                continue
            imps = [f for f in imp_by_slot.get(slot, []) if start <= f <= end]
            if not imps:
                continue
            seq_rs, offsets = resample_segment(seq, imps, start, fps,
                                               target_fps)
            segments.append({"slot": slot, "fps_orig": fps,
                             "start": start, "seq": seq_rs.astype(np.float32),
                             "impacts": offsets})

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(segments, f)
    n_imp = sum(len(s["impacts"]) for s in segments)
    print(f"[OK] {stem}: {len(segments)} segmentos, {n_imp} impactos "
          f"-> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Extrae streams continuos")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/streams"))
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Resolución de inferencia (por defecto la del "
                             "config; baja a 960 para ir más rápido)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    imgsz = args.imgsz or cfg["pose"]["imgsz"]
    conf = cfg["pose"]["conf_threshold"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.all:
        videos = [Path("data/raw") / f"{c.stem}.mp4"
                  for c in sorted(Path("data/labels").glob("*.csv"))]
        videos = [v for v in videos if v.exists()]
    elif args.video:
        videos = [args.video]
    else:
        sys.exit("[ERROR] Indica --video o --all")

    from ultralytics import YOLO
    model = YOLO(cfg["pose"]["model"])
    model.to("cuda" if device.type == "cuda" else "cpu")
    print(f"[INFO] {len(videos)} vídeo(s), device={device}")
    for v in videos:
        extract_video(v, model, cfg, imgsz, conf, device, args.out_dir)


if __name__ == "__main__":
    main()
