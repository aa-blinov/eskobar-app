#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Калибровка вероятностей browser-голов через temperature scaling.

На validation-сплите (seed 43, как eval) подбирается температура T,
минимизирующая NLL: softmax(logits / T). T сохраняется в web/head*.json
и применяется в JS и в Python (LogregHead).

Запуск: python calibrate_heads.py
"""

import json
import os
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).parent

MODELS = {
    "tiny": ("intfloat/multilingual-e5-small", "query: ", "web/head_tiny.json", False),
    "lite": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", "web/head.json", False),
    "full": ("BAAI/bge-m3", "", "web/head_bge_m3.json", False),
    "tiny-mlp": ("intfloat/multilingual-e5-small", "query: ", "web/head_tiny_mlp.json", True),
    "lite-mlp": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", "web/head_mlp.json", True),
    "full-mlp": ("BAAI/bge-m3", "", "web/head_bge_m3_mlp.json", True),
}
CLASSES = ["норм", "так себе", "хуйня"]


def nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    z = logits / T
    z -= z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def main() -> None:
    from browser_model import embed
    from eval import stratified_split

    seed = json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
    living = json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    data = seed + living
    _, rest = stratified_split(data, 0.25, seed=42)
    val, _ = stratified_split(rest, 0.20, seed=43)
    texts = [d["text"] for d in val]
    y = np.array([CLASSES.index(d["label"]) for d in val])
    print(f"Calibration on {len(val)} validation examples\n")

    for key, (model_name, prefix, head_rel, is_mlp) in MODELS.items():
        if not (BASE_DIR / head_rel).exists():
            print(f"{key:9} SKIPPED (no {head_rel}; run train_mlp_heads.py)")
            continue
        os.environ["ESCOBAR_BROWSER_MODEL"] = model_name
        os.environ["ESCOBAR_PREFIX"] = prefix
        # browser_model читает env на импорте; перезагружаем модуль.
        import importlib
        import browser_model
        importlib.reload(browser_model)

        X = browser_model.embed(texts)
        head_path = BASE_DIR / head_rel
        head = json.loads(head_path.read_text(encoding="utf-8"))
        if is_mlp:
            W1 = np.array(head["W1"], dtype=np.float32)
            b1 = np.array(head["b1"], dtype=np.float32)
            W2 = np.array(head["W2"], dtype=np.float32)
            b2 = np.array(head["b2"], dtype=np.float32)
            logits = np.maximum(X @ W1 + b1, 0) @ W2 + b2
        else:
            W = np.array(head["W"], dtype=np.float32)
            b = np.array(head["b"], dtype=np.float32)
            logits = X @ W + b

        best_T, best_nll = 1.0, nll(logits, y, 1.0)
        for T in np.concatenate([np.arange(0.3, 1.0, 0.05), np.arange(1.0, 5.01, 0.1)]):
            value = nll(logits, y, float(T))
            if value < best_nll:
                best_T, best_nll = float(T), value

        before = nll(logits, y, 1.0)
        head["temperature"] = round(best_T, 3)
        head_path.write_text(json.dumps(head, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{key:5} ({model_name.split('/')[-1]}): T={best_T:.2f}  "
              f"NLL {before:.4f} -> {best_nll:.4f}")

    print("\nTemperatures written into web/head*.json — JS and Python apply them.")


if __name__ == "__main__":
    main()
