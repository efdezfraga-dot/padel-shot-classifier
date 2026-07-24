"""
Validación leave-one-video-out (LOVO)
======================================
Para cada vídeo, entrena con el resto y evalúa sobre ese vídeo. Repite para
LSTM y ST-GCN, y reporta media ± desviación por clase y F1-macro global.
Así se distingue una diferencia real entre modelos del ruido de evaluar
sobre un único vídeo con clases de pocas muestras.

Estrategia de validación: para cada fold, el vídeo de test se deja fuera y
otro vídeo (el siguiente cíclicamente) hace de validación para el early
stopping; los demás son entrenamiento. Ni val ni test filtran al train.

Uso:
    python scripts/cross_validate.py                    # lstm y stgcn
    python scripts/cross_validate.py --arch stgcn       # solo uno
    python scripts/cross_validate.py --epochs 60        # más rápido
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from src.datasets.shot_dataset import (ShotDataset, apply_class_merge,
                                       load_entries)
from src.training.trainer import evaluate, train_model
from src.utils import hard_exit


def entries_for(entries, stems):
    return [e for e in entries if e["stem"] in stems]


def run_arch(arch, videos, entries, classes, cfg, device, epochs, seed,
             use_velocity):
    """Corre LOVO para una arquitectura. Devuelve dict de resultados."""
    tr_cfg = cfg["training"]
    exclude_dudosa = tr_cfg.get("exclude_dudosa_from_eval", True)
    layout = "graph" if arch == "stgcn" else "flat"

    macro_per_fold = []
    per_class = defaultdict(list)  # clase -> [f1 por fold donde aparece]

    for i, test_video in enumerate(videos):
        val_video = videos[(i + 1) % len(videos)]
        train_videos = [v for v in videos if v not in (test_video, val_video)]

        train_e = entries_for(entries, train_videos)
        val_e = entries_for(entries, [val_video])
        # test: excluir dudosas de la evaluación, como en el split normal
        test_e = [e for e in entries_for(entries, [test_video])
                  if not (exclude_dudosa and e["confianza"] == "dudosa")]

        model, _ = train_model(arch, classes, train_e, val_e, cfg, device,
                               seed=seed, epochs=epochs, verbose=False,
                               use_velocity=use_velocity)
        test_ds = ShotDataset(test_e, classes, augment=False, layout=layout,
                              use_velocity=use_velocity)
        loader = DataLoader(test_ds, batch_size=tr_cfg["batch_size"])
        ys, preds, _ = evaluate(model, loader, device)

        macro = f1_score(ys, preds, average="macro")
        macro_per_fold.append(macro)
        f1s = f1_score(ys, preds, average=None, labels=range(len(classes)),
                       zero_division=0)
        present = set(ys.tolist())
        for idx, c in enumerate(classes):
            if idx in present:  # solo folds donde la clase existe en test
                per_class[c].append(f1s[idx])
        print(f"  [{arch}] fold {i+1}/{len(videos)} test={test_video} "
              f"(val={val_video}) -> F1-macro {macro:.3f}")

    return {"macro": macro_per_fold, "per_class": per_class}


def print_table(results, classes):
    print("\n" + "=" * 62)
    print("RESULTADOS LEAVE-ONE-VIDEO-OUT  (media ± desviación entre folds)")
    print("=" * 62)
    archs = list(results)
    header = "clase".ljust(14) + "".join(a.center(16) for a in archs)
    print(header)
    print("-" * len(header))
    for c in classes:
        row = c.ljust(14)
        for a in archs:
            vals = results[a]["per_class"].get(c, [])
            if vals:
                row += f"{np.mean(vals):.3f}±{np.std(vals):.2f}".center(16)
            else:
                row += "-".center(16)
        print(row)
    print("-" * len(header))
    row = "F1-MACRO".ljust(14)
    for a in archs:
        m = results[a]["macro"]
        row += f"{np.mean(m):.3f}±{np.std(m):.2f}".center(16)
    print(row)
    print("=" * 62)


def main():
    parser = argparse.ArgumentParser(description="Validación leave-one-video-out")
    parser.add_argument("--arch", choices=["lstm", "stgcn", "both"],
                        default="both")
    parser.add_argument("--velocity", action="store_true",
                        help="Añadir canales de velocidad (dx, dy) por keypoint")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--epochs", type=int, default=None,
                        help="Épocas por fold (por defecto, las del config)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    class_merge = cfg.get("class_merge")
    classes = apply_class_merge(cfg["classes"], class_merge)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entries = load_entries(Path("data/keypoints"), class_merge=class_merge)
    videos = sorted({e["stem"] for e in entries})
    print(f"[INFO] Dispositivo: {device} | {len(videos)} vídeos: {videos}")
    print(f"[INFO] {len(entries)} secuencias | {len(classes)} clases "
          f"| merge={class_merge} | velocidad={args.velocity}")

    archs = ["lstm", "stgcn"] if args.arch == "both" else [args.arch]
    results = {}
    for arch in archs:
        print(f"\n[INFO] === {arch.upper()} ({len(videos)} folds) ===")
        results[arch] = run_arch(arch, videos, entries, classes, cfg, device,
                                 args.epochs, args.seed, args.velocity)

    print_table(results, classes)

    suffix = "_vel" if args.velocity else ""
    out_path = Path(cfg["paths"]["outputs"]) / f"lovo_results{suffix}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("arch,metric,mean,std,n_folds\n")
        for arch in archs:
            m = results[arch]["macro"]
            f.write(f"{arch},f1_macro,{np.mean(m):.4f},{np.std(m):.4f},"
                    f"{len(m)}\n")
            for c in classes:
                vals = results[arch]["per_class"].get(c, [])
                if vals:
                    f.write(f"{arch},{c},{np.mean(vals):.4f},"
                            f"{np.std(vals):.4f},{len(vals)}\n")
    print(f"[OK] Resultados guardados en {out_path}")
    hard_exit(0)


if __name__ == "__main__":
    main()
