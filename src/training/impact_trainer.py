"""
Entrenamiento y evaluación reutilizables del detector de impacto.
Compartido por train_impact.py (un split) y cross_validate_impact.py (LOVO).
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import find_peaks
from torch.utils.data import DataLoader

from src.datasets.impact_dataset import ImpactWindowDataset, window_features
from src.models.impact_net import ImpactNet

VAL_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def match(detected, labeled, tol):
    """Greedy 1-a-1 por cercanía. Devuelve (tp, fp, fn)."""
    used = [False] * len(detected)
    tp = 0
    for lab in labeled:
        best, best_d = -1, tol + 1
        for i, det in enumerate(detected):
            if not used[i] and abs(det - lab) < best_d:
                best, best_d = i, abs(det - lab)
        if best >= 0:
            used[best] = True
            tp += 1
    return tp, used.count(False), len(labeled) - tp


@torch.no_grad()
def segment_probs(model, seg, window, use_velocity, device):
    """Probabilidad de impacto por frame central del segmento."""
    L = seg["seq"].shape[0]
    half = window // 2
    centers = list(range(half, L - half))
    if not centers:
        return centers, np.zeros(0)
    batch = np.stack([window_features(seg["seq"][c - half: c + half + 1],
                                      use_velocity) for c in centers])
    x = torch.from_numpy(batch.astype(np.float32)).to(device)
    probs = torch.sigmoid(model(x)).cpu().numpy()
    return centers, probs


def _cache_probs(model, segments, window, use_velocity, device):
    """Precalcula (centers, probs, labeled) por segmento una sola vez."""
    cache = []
    for seg in segments:
        centers, probs = segment_probs(model, seg, window, use_velocity,
                                       device)
        labeled = [i for i in seg["impacts"] if window // 2 <= i]
        cache.append((centers, probs, labeled))
    return cache


def _score_cached(cache, thr, distance, tol):
    tp = fp = fn = 0
    for centers, probs, labeled in cache:
        if len(probs) == 0:
            fn += len(labeled)
            continue
        peaks, _ = find_peaks(probs, height=thr, distance=distance)
        detected = [centers[p] for p in peaks]
        a, b, c = match(detected, labeled, tol)
        tp += a; fp += b; fn += c
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp, fp, fn


def evaluate_peaks(model, segments, window, use_velocity, device, thr,
                   distance, tol):
    """Precision/recall/F1 de detección de picos sobre los segmentos."""
    cache = _cache_probs(model, segments, window, use_velocity, device)
    return _score_cached(cache, thr, distance, tol)


def best_threshold(model, segments, window, use_velocity, device, distance,
                   tol):
    """Umbral con mejor F1 sobre los segmentos (probs calculadas una vez)."""
    cache = _cache_probs(model, segments, window, use_velocity, device)
    best_thr, best_f1 = VAL_THRESHOLDS[0], -1.0
    for thr in VAL_THRESHOLDS:
        f1 = _score_cached(cache, thr, distance, tol)[2]
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1


def fit_impact(train_segs, val_segs, *, window, use_velocity, epochs, lr,
               device, tol, distance, seed=42, verbose=False):
    """Entrena ImpactNet. Con val_segs devuelve el mejor por F1-picos val;
    si val_segs es None (modo final/despliegue), entrena `epochs` fijas sobre
    todos los datos y devuelve el último estado."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    feats = 17 * (5 if use_velocity else 3)

    train_ds = ImpactWindowDataset(train_segs, window=window, augment=True,
                                   use_velocity=use_velocity, seed=seed)
    loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    labels = np.array(train_ds.labels())
    pos_weight = torch.tensor(
        [(labels == 0).sum() / max((labels == 1).sum(), 1)], device=device)

    model = ImpactNet(in_channels=feats).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_f1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.float().to(device)
            optim.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optim.step()
            losses.append(loss.item())
        if val_segs is None:
            if verbose:
                print(f"época {epoch:3d} | loss {np.mean(losses):.3f}")
            continue
        _, vf1 = best_threshold(model, val_segs, window, use_velocity, device,
                                distance, tol)
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
        if verbose:
            print(f"época {epoch:3d} | loss {np.mean(losses):.3f} "
                  f"| F1-picos val {vf1:.3f}")

    if best_state is None:  # modo final: último estado
        best_state = {k: v.cpu().clone()
                      for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_f1, best_state
