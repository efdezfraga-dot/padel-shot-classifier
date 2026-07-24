"""
Piezas compartidas del pipeline de inferencia (Fase 5): recolección de
detecciones pose+track y densificación de tracks. Las usan tanto
infer_video.py como calibrate_impacts.py.
"""

import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.extraction.roi import point_in_roi
from src.extraction.sequences import build_sequence, resolve_positions


def resample_to_fps(seq, fps, target_fps):
    """Remuestrea (N,17,3) de fps a target_fps. Devuelve (seq_rs, idxs) donde
    idxs[k] es el índice nativo del frame remuestreado k (para volver a mapear
    offsets al espacio de frames original)."""
    n = seq.shape[0]
    step = fps / target_fps
    idxs = np.clip(np.round(np.arange(0, n, step)).astype(int), 0, n - 1)
    return seq[idxs], idxs


def read_frame(video_path, index=0):
    cap = cv2.VideoCapture(str(video_path))
    if index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"[ERROR] No se puede leer el frame {index} de {video_path}")
    return frame


def _run_pose(model, frame, roi, imgsz, conf, device, store, anch, idx):
    result = model.track(frame, persist=True, verbose=False, imgsz=imgsz,
                         conf=conf, quantize=16, device=device)[0]
    if result.boxes.id is not None:
        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        kps = result.keypoints.data.cpu().numpy()
        for tid, box, kp in zip(ids, boxes, kps):
            ax, ay = (box[0] + box[2]) / 2.0, box[3]
            if roi is not None and not point_in_roi(roi, ax, ay):
                continue
            store[idx][tid] = kp
            anch[idx][tid] = (ax, ay)


def collect_detections(model, video_path, roi, imgsz, conf, device,
                       scene_filter, max_frames=None, spans=None):
    """Corre pose+track sobre el vídeo. Devuelve:
       frame_store: idx -> {track_id: kps(17,3)}
       anchors:     idx -> {track_id: (x, y) de los pies}
       main_frames: set de frames de vista principal
       total:       nº de frames procesados

    Si se dan `spans` (lista de (ini, fin) inclusivos), solo se procesan esos
    tramos (el tracker se reinicia entre tramos no contiguos).
    """
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_store = defaultdict(dict)
    anchors = defaultdict(dict)
    main_frames = set()

    if spans is not None:
        n_span_frames = sum(min(e, total - 1) - max(0, s) + 1
                            for s, e in spans)
        done = 0
        for start, end in spans:
            start, end = max(0, start), min(end, total - 1)
            if hasattr(model, "predictor") and model.predictor is not None:
                for tr in getattr(model.predictor, "trackers", []):
                    tr.reset()
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for idx in range(start, end + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                main_frames.add(idx)
                _run_pose(model, frame, roi, imgsz, conf, device,
                          frame_store, anchors, idx)
                done += 1
                if done % 1000 == 0:
                    print(f"    ... {done}/{n_span_frames} frames (pose+track)")
        cap.release()
        return frame_store, anchors, main_frames, total

    if max_frames:
        total = min(total, max_frames)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        is_main = scene_filter.update(frame) if scene_filter else True
        if is_main:
            main_frames.add(idx)
            _run_pose(model, frame, roi, imgsz, conf, device, frame_store,
                      anchors, idx)
        idx += 1
        if idx % 1000 == 0:
            print(f"    ... {idx}/{total} frames (pose+track)")
    cap.release()
    return frame_store, anchors, main_frames, total


def densify_track(frame_store, tid):
    """Serie densa (start, seq(T,17,3), track_frames) de un track/slot."""
    frames = sorted(f for f in frame_store if tid in frame_store[f])
    start, end = frames[0], frames[-1]
    indices = list(range(start, end + 1))
    track_frames = {f: frame_store[f][tid] for f in frames}
    seq, _ = build_sequence(track_frames, indices)
    return start, seq, track_frames


def build_slot_store(frame_store, anchors, y_mid, x_mid):
    """Re-agrupa las detecciones por SLOT (near_left/near_right/far_left/
    far_right) en vez de por track_id de ByteTrack.

    La cámara es fija, así que la posición de los pies determina el slot en
    cada frame (resolve_positions). Esto da 4 series continuas —la misma
    semántica que las etiquetas— y evita la fragmentación de ByteTrack (que
    se rompe en oclusiones y en los saltos del filtro de plano).
    """
    slot_store = defaultdict(dict)
    slot_anchors = defaultdict(dict)
    for idx, dets in frame_store.items():
        packed = [{"track_id": tid, "anchor": anchors[idx][tid]}
                  for tid in dets]
        positions = resolve_positions(packed, y_mid, x_mid)  # slot -> tid
        for slot, tid in positions.items():
            slot_store[idx][slot] = dets[tid]
            slot_anchors[idx][slot] = anchors[idx][tid]
    return slot_store, slot_anchors


def save_detections_cache(path, frame_store, anchors, main_frames):
    """Cachea las detecciones crudas (pose+track es lo caro; el resto es barato)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"frame_store": dict(frame_store),
                     "anchors": dict(anchors),
                     "main_frames": main_frames}, f)


def load_detections_cache(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        d = pickle.load(f)
    fs = defaultdict(dict, d["frame_store"])
    an = defaultdict(dict, d["anchors"])
    return fs, an, d["main_frames"]
