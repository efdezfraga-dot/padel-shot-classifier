"""
Baseline "tonto" de referencia — detector de bugs del pipeline
===============================================================
Clasificador Random Forest sobre estadísticas simples de la secuencia
(velocidades de muñecas, alturas de manos, extensión de brazos...).
Si el BiLSTM no supera con claridad a este baseline, el problema está
en los datos, no en el modelo.

Usa exactamente el mismo split por vídeo que train_lstm.py.

Uso:
    python scripts/baseline_stats.py
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.shot_dataset import (apply_class_merge, load_entries,
                                       normalize_sequence, split_entries)
from src.utils import hard_exit

# índices COCO
L_WRIST, R_WRIST = 9, 10
L_ELBOW, R_ELBOW = 7, 8
L_SHOULDER, R_SHOULDER = 5, 6
NOSE = 0


def features(seq_raw: np.ndarray) -> np.ndarray:
    """Estadísticas simples de una secuencia normalizada (T, 17, 3)."""
    seq = normalize_sequence(seq_raw)
    xy = seq[..., :2]
    feats = []

    for wrist in (L_WRIST, R_WRIST):
        speed = np.linalg.norm(np.diff(xy[:, wrist], axis=0), axis=1)
        feats += [speed.max(), speed.mean(), speed.std(),
                  float(np.argmax(speed)) / len(speed)]
        # altura de la mano (y negativa = arriba en coords de imagen)
        height = -xy[:, wrist, 1]
        feats += [height.max(), height.mean()]
        # extensión del brazo (muñeca-hombro)
        shoulder = L_SHOULDER if wrist == L_WRIST else R_SHOULDER
        ext = np.linalg.norm(xy[:, wrist] - xy[:, shoulder], axis=1)
        feats += [ext.max(), ext.mean()]

    # lateralidad del golpe: x medio de cada muñeca
    feats += [xy[:, L_WRIST, 0].mean(), xy[:, R_WRIST, 0].mean()]
    # altura de la cabeza (agachado vs estirado)
    feats += [(-xy[:, NOSE, 1]).max(), (-xy[:, NOSE, 1]).min()]
    # confianza media (proxy de calidad/distancia)
    feats += [float(seq[..., 2].mean())]

    return np.array(feats, dtype=np.float32)


def to_xy(entries, classes):
    class_to_idx = {c: i for i, c in enumerate(classes)}
    X = np.stack([features(e["seq"]) for e in entries])
    y = np.array([class_to_idx[e["clase"]] for e in entries])
    return X, y


def main():
    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    class_merge = cfg.get("class_merge")
    classes = apply_class_merge(cfg["classes"], class_merge)

    entries = load_entries(Path("data/keypoints"), class_merge=class_merge)
    splits = split_entries(entries, cfg["split"],
                           cfg["training"].get("exclude_dudosa_from_eval",
                                               True))
    X_train, y_train = to_xy(splits["train"], classes)
    X_test, y_test = to_xy(splits["test"], classes)
    print(f"[INFO] train: {X_train.shape}, test: {X_test.shape}, "
          f"{X_train.shape[1]} features")

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    f1 = f1_score(y_test, preds, average="macro")
    print(f"\n===== BASELINE ESTADÍSTICAS — F1-macro test: {f1:.3f} =====")
    print(classification_report(y_test, preds, target_names=classes,
                                labels=range(len(classes)), digits=3,
                                zero_division=0))
    print("El BiLSTM debe superar esta cifra con claridad; si no, "
          "sospecha del pipeline de datos.")
    hard_exit(0)  # ver src/utils.py: evita el crash de teardown en Windows


if __name__ == "__main__":
    main()
