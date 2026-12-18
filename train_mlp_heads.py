#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
П.5: MLP-головы для браузерных моделей (рядом с logreg-головами).

Для каждой из трёх браузерных моделей (те же что в train_all.py):
1. Честный eval на общем сплите (test 25% seed 42, val 20% seed 43):
   logreg vs MLP на одних и тех же эмбеддингах.
2. Финальное обучение MLP на ВСЕХ живых данных -> web/head*_mlp.json.

Запуск: python train_mlp_heads.py
Требует закэшированных эмбеддингов (они уже есть: embeddings_*.npz).
"""

import importlib
import json
import os
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).parent

MODELS = [
    # (key, model_name, prefix, mlp_head_out)
    ("tiny", "intfloat/multilingual-e5-small", "query: ", "web/head_tiny_mlp.json"),
    ("lite", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", "web/head_mlp.json"),
    ("full", "BAAI/bge-m3", "", "web/head_bge_m3_mlp.json"),
]


def accuracy(probas: np.ndarray, y: np.ndarray) -> float:
    pred = probas.argmax(axis=1)
    return float(np.mean(pred == y))


def main() -> None:
    from eval import stratified_split

    seed = json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
    living = json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    data = seed + living
    test, rest = stratified_split(data, 0.25, seed=42)
    val, train = stratified_split(rest, 0.20, seed=43)
    print(f"train={len(train)}, val={len(val)}, test={len(test)}\n")

    import browser_model
    from browser_model import CLASSES, LogregHead, MLPHead

    for key, model_name, prefix, out_rel in MODELS:
        os.environ["ESCOBAR_BROWSER_MODEL"] = model_name
        os.environ["ESCOBAR_PREFIX"] = prefix
        importlib.reload(browser_model)
        from browser_model import CLASSES, LogregHead, MLPHead, embed  # noqa: F811

        X_train = embed([s["text"] for s in train])
        X_val = embed([s["text"] for s in val])
        X_test = embed([s["text"] for s in test])
        y_train = np.array([CLASSES.index(s["label"]) for s in train])
        y_val = np.array([CLASSES.index(s["label"]) for s in val])
        y_test = np.array([CLASSES.index(s["label"]) for s in test])

        logreg = LogregHead().fit(X_train, y_train)
        # Небольшая сетка по val (test не трогаем до выбора конфигурации).
        GRID = [
            {"lr": 0.003, "l2": 1e-3, "hidden": 32},
            {"lr": 0.003, "l2": 1e-2, "hidden": 32},
            {"lr": 0.01, "l2": 1e-3, "hidden": 32},
            {"lr": 0.01, "l2": 1e-2, "hidden": 64},
            {"lr": 0.003, "l2": 1e-2, "hidden": 64},
            {"lr": 0.01, "l2": 1e-1, "hidden": 64},
        ]
        best = None
        for cfg in GRID:
            cand = MLPHead(epochs=5000, **cfg).fit(X_train, y_train, X_val, y_val)
            va = accuracy(cand.predict_proba(X_val), y_val)
            if best is None or va > best[0]:
                best = (va, cfg, cand.best_epoch_)
        val_acc, cfg, best_epoch = best
        mlp = MLPHead(epochs=5000, **cfg).fit(X_train, y_train, X_val, y_val)
        print(f"{key} ({model_name.split('/')[-1]}):")
        print(f"  logreg: val={accuracy(logreg.predict_proba(X_val), y_val):.1%} "
              f"TEST={accuracy(logreg.predict_proba(X_test), y_test):.1%}")
        print(f"  MLP {cfg} (epoch {mlp.best_epoch_}): "
              f"val={accuracy(mlp.predict_proba(X_val), y_val):.1%} "
              f"TEST={accuracy(mlp.predict_proba(X_test), y_test):.1%}")

        # Финальная голова на всех данных, эпох столько же, сколько выбрано по val.
        X_all = embed([s["text"] for s in data])
        y_all = np.array([CLASSES.index(s["label"]) for s in data])
        final = MLPHead(epochs=max(best_epoch, 50), **cfg).fit(X_all, y_all)
        out = BASE_DIR / out_rel
        final.save(out)
        print(f"  final MLP train acc={accuracy(final.predict_proba(X_all), y_all):.1%}"
              f" -> {out_rel}\n")

    print("Done. Run calibrate_heads.py to fit temperatures for the MLP heads.")


if __name__ == "__main__":
    main()
