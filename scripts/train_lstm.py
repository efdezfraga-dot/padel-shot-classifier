"""
Fase 3 — Entrenamiento del baseline BiLSTM
===========================================
Entrena sobre las secuencias de data/keypoints/ con split por vídeo,
class weights, early stopping por F1-macro de validación y TensorBoard.
Al final evalúa el mejor checkpoint sobre test y guarda la matriz de
confusión + informe por clase en outputs/.

Uso:
    python scripts/train_lstm.py
    python scripts/train_lstm.py --epochs 50 --lr 5e-4
    tensorboard --logdir runs
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score)
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.shot_dataset import ShotDataset, load_entries, split_entries
from src.models.lstm import BiLSTMClassifier
from src.utils import hard_exit


def evaluate(model, loader, device):
    """Devuelve (y_true, y_pred, loss_media)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    ys, preds, losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(criterion(logits, y).item())
            ys.extend(y.cpu().tolist())
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    return np.array(ys), np.array(preds), float(np.mean(losses))


def save_confusion_png(cm: np.ndarray, classes: list, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=8)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Entrena el baseline BiLSTM")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/config.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="lstm",
                        help="Nombre para checkpoint/logs/salidas")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    classes = cfg["classes"]
    tr_cfg = cfg["training"]
    epochs = args.epochs or tr_cfg["epochs"]
    lr = args.lr or tr_cfg["lr"]
    batch_size = args.batch_size or tr_cfg["batch_size"]
    patience = tr_cfg["early_stopping_patience"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Dispositivo: {device}")

    # --- Datos ---
    entries = load_entries(Path("data/keypoints"))
    splits = split_entries(entries, cfg["split"],
                           tr_cfg.get("exclude_dudosa_from_eval", True))
    for name, group in splits.items():
        videos = sorted({e["stem"] for e in group})
        print(f"[INFO] {name}: {len(group)} secuencias {videos}")
    if not all(splits.values()):
        sys.exit("[ERROR] Algún split está vacío; revisa config.split")

    train_ds = ShotDataset(splits["train"], classes, augment=True,
                           seed=args.seed)
    val_ds = ShotDataset(splits["val"], classes, augment=False)
    test_ds = ShotDataset(splits["test"], classes, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # class weights inversos a la frecuencia en train
    counts = np.bincount(train_ds.labels(), minlength=len(classes))
    weights = counts.sum() / np.maximum(counts, 1) / len(classes)
    print("[INFO] Class weights:",
          {c: round(float(w), 2) for c, w in zip(classes, weights)})

    # --- Modelo ---
    model = BiLSTMClassifier(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=tr_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5)

    writer = SummaryWriter(comment=f"_{args.tag}")
    ckpt_path = Path(cfg["paths"]["checkpoints"]) / f"{args.tag}_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_f1, best_epoch = -1.0, -1
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(loss.item())

        ys, preds, val_loss = evaluate(model, val_loader, device)
        val_f1 = f1_score(ys, preds, average="macro")
        scheduler.step(val_f1)

        writer.add_scalar("loss/train", float(np.mean(train_losses)), epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("f1_macro/val", val_f1, epoch)
        marker = ""
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            torch.save({"model": model.state_dict(), "classes": classes,
                        "epoch": epoch, "val_f1": val_f1}, ckpt_path)
            marker = "  * mejor"
        print(f"época {epoch:3d} | loss train {np.mean(train_losses):.3f} "
              f"| loss val {val_loss:.3f} | F1-macro val {val_f1:.3f}{marker}")

        if epoch - best_epoch >= patience:
            print(f"[INFO] Early stopping (sin mejora en {patience} épocas)")
            break

    # --- Evaluación final sobre test con el mejor checkpoint ---
    print(f"\n[INFO] Mejor época: {best_epoch} (F1-macro val {best_f1:.3f})")
    model.load_state_dict(torch.load(ckpt_path, weights_only=False)["model"])
    ys, preds, _ = evaluate(model, test_loader, device)
    test_f1 = f1_score(ys, preds, average="macro")
    print(f"\n===== TEST ({sorted({e['stem'] for e in splits['test']})}) "
          f"F1-macro: {test_f1:.3f} =====")
    report = classification_report(ys, preds, target_names=classes,
                                   labels=range(len(classes)), digits=3,
                                   zero_division=0)
    print(report)

    out_dir = Path(cfg["paths"]["outputs"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"report_{args.tag}.txt").write_text(
        f"F1-macro test: {test_f1:.3f}\n\n{report}", encoding="utf-8")
    cm = confusion_matrix(ys, preds, labels=range(len(classes)))
    save_confusion_png(cm, classes, out_dir / f"confusion_{args.tag}.png")
    print(f"[OK] Informe y matriz de confusión en {out_dir}/ | "
          f"checkpoint: {ckpt_path}")
    # flush() y no close(): el join de hilos de close() es donde aborta el
    # teardown en Windows; los eventos ya quedan escritos con flush()
    writer.flush()
    hard_exit(0)  # ver src/utils.py: evita el crash de teardown en Windows


if __name__ == "__main__":
    main()
