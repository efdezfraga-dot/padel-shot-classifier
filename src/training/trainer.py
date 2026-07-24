"""
Bucle de entrenamiento reutilizable (compartido por train.py y la validación
cruzada). Entrena un modelo con early stopping por F1-macro de validación y
devuelve el modelo con los mejores pesos (en memoria, sin tocar disco).
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.shot_dataset import ShotDataset
from src.models.graph import build_adjacency
from src.models.lstm import BiLSTMClassifier
from src.models.stgcn import STGCN


NUM_KEYPOINTS = 17


def build_model(arch: str, num_classes: int, device,
                features_per_kp: int = 3):
    """Crea el modelo y devuelve (modelo, layout del Dataset).

    features_per_kp: 3 (x,y,conf) o 5 (+dx,dy si se usa velocidad).
    """
    if arch == "lstm":
        model = BiLSTMClassifier(input_size=NUM_KEYPOINTS * features_per_kp,
                                 num_classes=num_classes)
        return model.to(device), "flat"
    if arch == "stgcn":
        A = torch.from_numpy(build_adjacency())
        model = STGCN(A, in_channels=features_per_kp, num_classes=num_classes)
        return model.to(device), "graph"
    raise ValueError(f"arch desconocida: {arch}")


def class_weights(labels: list, num_classes: int) -> np.ndarray:
    """Pesos inversos a la frecuencia (para CrossEntropyLoss)."""
    counts = np.bincount(labels, minlength=num_classes)
    return counts.sum() / np.maximum(counts, 1) / num_classes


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


def train_model(arch, classes, train_entries, val_entries, cfg, device,
                seed=42, epochs=None, lr=None, verbose=True, writer=None,
                use_velocity=False):
    """Entrena y devuelve (modelo con mejores pesos, mejor F1-macro val).

    No guarda checkpoint en disco: mantiene el mejor estado en memoria, lo
    que es ideal para la validación cruzada (muchos entrenamientos seguidos).
    """
    from sklearn.metrics import f1_score
    tr_cfg = cfg["training"]
    epochs = epochs or tr_cfg["epochs"]
    lr = lr or tr_cfg["lr"]
    batch_size = tr_cfg["batch_size"]
    patience = tr_cfg["early_stopping_patience"]
    features_per_kp = 5 if use_velocity else 3

    torch.manual_seed(seed)
    np.random.seed(seed)

    model, layout = build_model(arch, len(classes), device, features_per_kp)
    train_ds = ShotDataset(train_entries, classes, augment=True, seed=seed,
                           layout=layout, use_velocity=use_velocity)
    val_ds = ShotDataset(val_entries, classes, augment=False, layout=layout,
                         use_velocity=use_velocity)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    weights = class_weights(train_ds.labels(), len(classes))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=tr_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5)

    best_f1, best_epoch, best_state = -1.0, -1, None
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

        if writer is not None:
            writer.add_scalar("loss/train", float(np.mean(train_losses)), epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("f1_macro/val", val_f1, epoch)

        marker = ""
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            marker = "  * mejor"
        if verbose:
            print(f"época {epoch:3d} | loss train {np.mean(train_losses):.3f} "
                  f"| loss val {val_loss:.3f} | F1-macro val "
                  f"{val_f1:.3f}{marker}")

        if epoch - best_epoch >= patience:
            if verbose:
                print(f"[INFO] Early stopping (sin mejora en {patience})")
            break

    model.load_state_dict(best_state)
    return model, best_f1
