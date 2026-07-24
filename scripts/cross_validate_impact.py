"""
Validación leave-one-video-out del detector de impacto
=======================================================
Entrena el detector 8 veces, dejando cada vídeo fuera como test, y reporta
precisión/recall/F1 de detección de golpeo por fold y media ± desviación.
Da el número honesto del detector (el 0.59 salió de un solo fold difícil).

El umbral de decisión se elige en el vídeo de validación de cada fold (no en
test), para no inflar el resultado.

Uso:
    python scripts/cross_validate_impact.py --velocity
    python scripts/cross_validate_impact.py --velocity --epochs 30
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.impact_dataset import load_streams
from src.training.impact_trainer import (best_threshold, evaluate_peaks,
                                         fit_impact)
from src.utils import hard_exit


def main():
    parser = argparse.ArgumentParser(description="LOVO del detector de impacto")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--window", type=int, default=31)
    parser.add_argument("--tol", type=int, default=3)
    parser.add_argument("--velocity", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_fps = cfg["sequence"]["target_fps"]
    distance = max(1, int(round(target_fps * 0.6)))

    all_segs = load_streams("data/streams")
    videos = sorted({s["video"] for s in all_segs})
    print(f"[INFO] device={device} | {len(videos)} vídeos: {videos} | "
          f"velocidad={args.velocity}")

    rows = []
    print(f"\n{'test':>9} {'val':>9} {'thr':>5} {'prec':>6} {'recall':>7} "
          f"{'F1':>6}")
    print("-" * 46)
    for i, test_v in enumerate(videos):
        val_v = videos[(i + 1) % len(videos)]
        train_v = [v for v in videos if v not in (test_v, val_v)]
        train_segs = [s for s in all_segs if s["video"] in train_v]
        val_segs = [s for s in all_segs if s["video"] == val_v]
        test_segs = [s for s in all_segs if s["video"] == test_v]

        model, _, _ = fit_impact(
            train_segs, val_segs, window=args.window,
            use_velocity=args.velocity, epochs=args.epochs, lr=args.lr,
            device=device, tol=args.tol, distance=distance, seed=args.seed,
            verbose=False)
        thr, _ = best_threshold(model, val_segs, args.window, args.velocity,
                                device, distance, args.tol)
        prec, rec, f1, *_ = evaluate_peaks(model, test_segs, args.window,
                                           args.velocity, device, thr,
                                           distance, args.tol)
        rows.append((test_v, prec, rec, f1))
        print(f"{test_v:>9} {val_v:>9} {thr:>5.2f} {prec:>6.3f} "
              f"{rec:>7.3f} {f1:>6.3f}")

    print("-" * 46)
    P = np.array([r[1] for r in rows])
    R = np.array([r[2] for r in rows])
    F = np.array([r[3] for r in rows])
    print(f"{'MEDIA':>9} {'':>9} {'':>5} {P.mean():>6.3f} {R.mean():>7.3f} "
          f"{F.mean():>6.3f}")
    print(f"{'DESV':>9} {'':>9} {'':>5} {P.std():>6.3f} {R.std():>7.3f} "
          f"{F.std():>6.3f}")
    print(f"\n[RESULTADO] F1 detección de golpeo (LOVO): "
          f"{F.mean():.3f} ± {F.std():.3f}  | un fold (video6): 0.592 | "
          f"heurística: 0.288")

    out = Path(cfg["paths"]["outputs"]) / "lovo_impact.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("test_video,precision,recall,f1\n")
        for v, p, r, fscore in rows:
            f.write(f"{v},{p:.4f},{r:.4f},{fscore:.4f}\n")
        f.write(f"MEAN,{P.mean():.4f},{R.mean():.4f},{F.mean():.4f}\n")
        f.write(f"STD,{P.std():.4f},{R.std():.4f},{F.std():.4f}\n")
    print(f"[OK] {out}")
    hard_exit(0)


if __name__ == "__main__":
    main()
