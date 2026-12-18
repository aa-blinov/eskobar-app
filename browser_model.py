#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Браузерная модель: paraphrase-multilingual-MiniLM-L12-v2 (118M params, 384-d)
+ logreg-голова. Та же архитектура что BGE, но модель лёгкая для ONNX/int8.

Эмбеддинги кэшируются в embeddings_minilm.npz.
Голова сохраняется в browser_head.npz + browser_head.json (веса для JS).
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

MODEL_NAME = os.environ.get(
    "ESCOBAR_BROWSER_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
# E5-модели требуют префикса ('query: ' / 'passage: '); для остальных пусто.
PREFIX = os.environ.get("ESCOBAR_PREFIX", "")
_CACHE_TAG = MODEL_NAME.replace("/", "_").replace("-", "_")
CLASSES = ["норм", "так себе", "хуйня"]
BASE_DIR = Path(__file__).parent
CACHE_PATH = BASE_DIR / f"embeddings_{_CACHE_TAG}.npz"
HEAD_NPZ = BASE_DIR / "browser_head.npz"
HEAD_JSON = BASE_DIR / "browser_head.json"

_encoder = None
_cache: dict = {}


def _load_cache() -> None:
    global _cache
    if _cache:
        return
    if CACHE_PATH.exists():
        data = np.load(CACHE_PATH, allow_pickle=False)
        _cache = {str(k): data[k] for k in data.files}


def _save_cache() -> None:
    if _cache:
        np.savez(CACHE_PATH, **_cache)


def get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(MODEL_NAME, device="cpu")
    return _encoder


def embed(texts: list[str]) -> np.ndarray:
    texts = [PREFIX + t for t in texts]
    _load_cache()
    result = [None] * len(texts)
    missing = []
    for i, t in enumerate(texts):
        key = hashlib.sha256(t.encode("utf-8")).hexdigest()
        if key in _cache:
            result[i] = _cache[key]
        else:
            missing.append((i, key, t))
    if missing:
        enc = get_encoder()
        vecs = enc.encode([t for _, _, t in missing], normalize_embeddings=True,
                          show_progress_bar=len(missing) > 20)
        for (i, key, _), v in zip(missing, vecs):
            v = np.asarray(v, dtype=np.float32)
            _cache[key] = v
            result[i] = v
        _save_cache()
    return np.stack(result)


class LogregHead:
    """Softmax-регрессия на numpy — та же голова что у BGE."""

    def __init__(self, lr: float = 1.0, epochs: int = 2000, l2: float = 1e-3):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.W = None
        self.b = None
        self.T = 1.0  # temperature scaling (calibrate_heads.py)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogregHead":
        n, dim = X.shape
        n_cls = len(CLASSES)
        rng = np.random.default_rng(42)
        self.W = rng.normal(0, 0.01, (dim, n_cls)).astype(np.float32)
        self.b = np.zeros(n_cls, dtype=np.float32)
        Y = np.eye(n_cls, dtype=np.float32)[y]
        for _ in range(self.epochs):
            logits = X @ self.W + self.b
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            grad = (P - Y) / n
            self.W -= self.lr * (X.T @ grad + self.l2 * self.W)
            self.b -= self.lr * grad.sum(axis=0)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = (x @ self.W + self.b) / self.T
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def save(self) -> None:
        np.savez(HEAD_NPZ, W=self.W, b=self.b, T=np.float32(self.T))
        # JSON для браузера: веса + метаданные модели
        HEAD_JSON.write_text(json.dumps({
            "model": MODEL_NAME,
            "classes": CLASSES,
            "W": self.W.tolist(),
            "b": self.b.tolist(),
            "temperature": self.T,
        }) + "\n", encoding="utf-8")

    @classmethod
    def load(cls) -> "LogregHead":
        data = np.load(HEAD_NPZ)
        head = cls()
        head.W = data["W"]
        head.b = data["b"]
        head.T = float(data["T"]) if "T" in data.files else 1.0
        return head


def load_living() -> list[dict]:
    seed = json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
    living = json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    return seed + living
