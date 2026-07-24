"""
Auditoría visual de secuencias extraídas — control de calidad Fase 2 → 3
=========================================================================
Reproduce secuencias aleatorias (estratificadas por clase) superponiendo el
esqueleto extraído sobre el vídeo original, con su etiqueta. Sirve para
verificar A OJO que:
  1. El esqueleto sigue al jugador correcto (asociación etiqueta→track).
  2. La clase etiquetada coincide con el golpe que se ve.
  3. El frame de impacto cae donde debe.

Uso:
    python scripts/audit_sequences.py --n 30
    python scripts/audit_sequences.py --clase bandeja --n 10

Controles durante el clip (y al terminar):
    r: repetir   f: marcar como sospechosa   n/ENTER/ESPACIO: siguiente
    q/ESC: salir
Las secuencias marcadas se apuntan en data/keypoints/audit_flags.csv.
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.extraction.drawing import draw_skeleton
from src.extraction.sequences import sample_source_indices

WINDOW = "Auditoria de secuencias"
FONT = cv2.FONT_HERSHEY_SIMPLEX
DISPLAY_MAX_WIDTH = 1280
PLAY_DELAY_MS = 80  # ~12 fps: mas lento que el real, para inspeccionar


def load_entries(keypoints_dir: Path) -> list:
    """Carga todas las secuencias + metadatos de los manifiestos."""
    entries = []
    for man_path in sorted(keypoints_dir.glob("*_manifest.csv")):
        stem = man_path.name[: -len("_manifest.csv")]
        sequences = np.load(keypoints_dir / f"{stem}.npz")["sequences"]
        with open(man_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["stem"] = stem
                row["seq"] = sequences[int(row["seq_index"])]
                entries.append(row)
    return entries


def stratified_sample(entries: list, n: int, clase: str | None,
                      seed: int) -> list:
    """n secuencias repartidas entre clases (round-robin aleatorio)."""
    rng = random.Random(seed)
    if clase:
        entries = [e for e in entries if e["clase"] == clase]
    by_class = defaultdict(list)
    for e in entries:
        by_class[e["clase"]].append(e)
    for group in by_class.values():
        rng.shuffle(group)
    classes = sorted(by_class)
    picked = []
    while len(picked) < min(n, len(entries)):
        progress = False
        for c in classes:
            if by_class[c] and len(picked) < n:
                picked.append(by_class[c].pop())
                progress = True
        if not progress:
            break
    # orden por vídeo/frame para minimizar seeks al reproducir
    picked.sort(key=lambda e: (e["stem"], int(e["frame_impacto"])))
    return picked


def read_window_frames(video_path: Path, indices: list) -> dict:
    """Lee del vídeo los frames de la ventana (lectura secuencial)."""
    needed = set(indices)
    lo, hi = max(0, min(indices)), max(indices)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    frames = {}
    for idx in range(lo, hi + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in needed:
            frames[idx] = frame
    cap.release()
    return frames


def play_entry(entry: dict, seq_cfg: dict, position: str) -> str:
    """Reproduce una secuencia. Devuelve 'next', 'flag' o 'quit'."""
    video_path = Path("data/raw") / entry["video"]
    if not video_path.exists():
        print(f"[WARN] no existe {video_path}; se salta")
        return "next"

    indices = sample_source_indices(
        int(entry["frame_impacto"]), float(entry["fps"]),
        seq_cfg["target_fps"], seq_cfg["pre_frames"], seq_cfg["post_frames"])
    frames = read_window_frames(video_path, indices)
    seq = entry["seq"]
    scale = None

    while True:  # bucle de repetición
        action = None
        for t, idx in enumerate(indices):
            frame = frames.get(idx)
            if frame is None:
                continue
            frame = frame.copy()
            kps = seq[t]
            # conf 0 = frame interpolado; dibujar igualmente (umbral ~0)
            draw_skeleton(frame, kps, conf_threshold=0.05)

            label = (f"[{position}] {entry['clase']} | {entry['jugador']}"
                     f" | {entry['stem']} seq {entry['seq_index']}"
                     f" | conf. anotador: {entry['confianza']}")
            if t == seq_cfg["pre_frames"]:
                label += "  << IMPACTO >>"
            if kps[:, 2].max() < 0.05:
                label += "  (frame interpolado)"
            cv2.putText(frame, label, (10, 30), FONT, 0.7,
                        (0, 255, 255), 2, cv2.LINE_AA)

            if scale is None:
                scale = min(1.0, DISPLAY_MAX_WIDTH / frame.shape[1])
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(PLAY_DELAY_MS) & 0xFF
            if key in (ord("q"), 27):
                return "quit"
            if key == ord("f"):
                return "flag"
            if key == ord("r"):
                action = "replay"
                break
            if key in (ord("n"), 13, 32):
                return "next"
        if action == "replay":
            continue

        key = cv2.waitKey(0) & 0xFF  # fin del clip: esperar decisión
        if key in (ord("q"), 27):
            return "quit"
        if key == ord("f"):
            return "flag"
        if key == ord("r"):
            continue
        return "next"


def save_flag(entry: dict, flags_path: Path) -> None:
    fields = ["video", "seq_index", "clase", "jugador", "frame_impacto"]
    new_file = not flags_path.exists()
    with open(flags_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow({k: entry[k] for k in fields})


def main():
    parser = argparse.ArgumentParser(
        description="Auditoría visual de secuencias extraídas")
    parser.add_argument("--n", type=int, default=30,
                        help="Número de secuencias a revisar")
    parser.add_argument("--clase", default=None,
                        help="Auditar solo una clase concreta")
    parser.add_argument("--seed", type=int, default=None,
                        help="Semilla (por defecto aleatoria)")
    parser.add_argument("--keypoints-dir", type=Path,
                        default=Path("data/keypoints"))
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        seq_cfg = yaml.safe_load(f)["sequence"]

    entries = load_entries(args.keypoints_dir)
    if not entries:
        sys.exit("[ERROR] No hay secuencias en data/keypoints/. "
                 "Ejecuta antes extract_sequences.py")
    seed = args.seed if args.seed is not None else random.randrange(10**6)
    picked = stratified_sample(entries, args.n, args.clase, seed)
    print(f"[INFO] {len(picked)} secuencias a revisar "
          f"(de {len(entries)} totales, semilla {seed})")

    flags_path = args.keypoints_dir / "audit_flags.csv"
    n_flagged = 0
    try:
        for i, entry in enumerate(picked, 1):
            action = play_entry(entry, seq_cfg, f"{i}/{len(picked)}")
            if action == "quit":
                break
            if action == "flag":
                save_flag(entry, flags_path)
                n_flagged += 1
                print(f"[FLAG] {entry['stem']} seq {entry['seq_index']} "
                      f"({entry['clase']}) marcada como sospechosa")
    finally:
        cv2.destroyAllWindows()

    print(f"[OK] Auditoría terminada: {n_flagged} sospechosas"
          + (f" apuntadas en {flags_path}" if n_flagged else ""))


if __name__ == "__main__":
    main()
