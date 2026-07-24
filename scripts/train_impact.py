"""
Entrenamiento del detector de impacto aprendido (un split)
===========================================================
Entrena ImpactNet y lo evalúa como DETECCIÓN de picos sobre el vídeo de test
(mismo criterio que calibrate_impacts.py), para comparar con la heurística
de velocidad (F1 ~0.28). Para el número robusto usa cross_validate_impact.py.

Uso:
    python scripts/train_impact.py --test-video video6 --val-video video2
    python scripts/train_impact.py --test-video video6 --velocity
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.impact_dataset import load_streams
from src.training.impact_trainer import evaluate_peaks, fit_impact
from src.utils import hard_exit


def main():
    parser = argparse.ArgumentParser(description="Entrena el detector de impacto")
    parser.add_argument("--test-video", default=None)
    parser.add_argument("--val-video", default=None)
    parser.add_argument("--final", action="store_true",
                        help="Checkpoint de despliegue: entrena con TODOS los "
                             "vídeos (sin val/test, épocas fijas)")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--window", type=int, default=31)
    parser.add_argument("--tol", type=int, default=3,
                        help="Tolerancia de emparejamiento (frames a 25fps)")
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

    if args.final:
        print(f"[INFO] FINAL: entrenando con TODOS los vídeos {videos} "
              f"({args.epochs} épocas, sin early stopping)")
        model, _, best_state = fit_impact(
            all_segs, None, window=args.window, use_velocity=args.velocity,
            epochs=args.epochs, lr=args.lr, device=device, tol=args.tol,
            distance=distance, seed=args.seed, verbose=True)
        feats = 17 * (5 if args.velocity else 3)
        ckpt = Path(cfg["paths"]["checkpoints"]) / "impact_net_final.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best_state, "window": args.window,
                    "use_velocity": args.velocity, "in_channels": feats}, ckpt)
        print(f"[OK] checkpoint final (rendimiento esperado LOVO ~0.78): "
              f"{ckpt}")
        hard_exit(0)

    if args.test_video not in videos:
        sys.exit(f"[ERROR] indica --test-video (de {videos}) o --final")
    val_video = args.val_video or next(v for v in videos
                                       if v != args.test_video)
    train_v = [v for v in videos if v not in (args.test_video, val_video)]
    print(f"[INFO] train={train_v} | val={val_video} | test={args.test_video}")

    train_segs = [s for s in all_segs if s["video"] in train_v]
    val_segs = [s for s in all_segs if s["video"] == val_video]
    test_segs = [s for s in all_segs if s["video"] == args.test_video]

    model, best_val, best_state = fit_impact(
        train_segs, val_segs, window=args.window,
        use_velocity=args.velocity, epochs=args.epochs, lr=args.lr,
        device=device, tol=args.tol, distance=distance, seed=args.seed,
        verbose=True)
    print(f"\n[INFO] Mejor F1 val: {best_val:.3f}")

    print(f"\n=== TEST ({args.test_video}) — detección de impacto ===")
    print(f"{'thr':>5} {'TP':>4} {'FP':>4} {'FN':>4} {'prec':>6} "
          f"{'recall':>7} {'F1':>6}")
    best = None
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        prec, rec, f1, tp, fp, fn = evaluate_peaks(
            model, test_segs, args.window, args.velocity, device, thr,
            distance, args.tol)
        print(f"{thr:>5.2f} {tp:>4} {fp:>4} {fn:>4} {prec:>6.3f} "
              f"{rec:>7.3f} {f1:>6.3f}")
        if best is None or f1 > best[0]:
            best = (f1, thr, prec, rec)
    print(f"\n[MEJOR] F1={best[0]:.3f} @ thr={best[1]} "
          f"(prec {best[2]:.3f}, recall {best[3]:.3f}) | heurística: 0.288")

    feats = 17 * (5 if args.velocity else 3)
    ckpt = Path(cfg["paths"]["checkpoints"]) / "impact_net.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "window": args.window,
                "use_velocity": args.velocity, "in_channels": feats}, ckpt)
    print(f"[OK] checkpoint: {ckpt}")
    hard_exit(0)


if __name__ == "__main__":
    main()
