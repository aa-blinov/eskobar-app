#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BGE-классификатор: deepvk/USER-bge-m3 (XLM-RoBERTa, sentence-transformers)
+ обучаемая голова поверх frozen эмбеддингов.

Режимы головы:
  - 'logreg': softmax-регрессия на numpy (full-batch GD, L2-регуляризация)
  - 'knn':    k ближайших соседей по cosine similarity (без обучения)

Эмбеддинги кэшируются в embeddings_cache.npz — повторные eval не пересчитывают.
Требует: pip install torch sentence-transformers (CPU достаточно).
"""

import hashlib
from pathlib import Path

import numpy as np

MODEL_NAME = "deepvk/USER-bge-m3"
CLASSES = ["норм", "так себе", "хуйня"]
BASE_DIR = Path(__file__).parent
CACHE_PATH = BASE_DIR / "embeddings_cache.npz"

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
    """Эмбеддинги текстов (len(texts), dim), L2-нормированные, с кэшем."""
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


class BgeClassifier:
    def __init__(self, mode: str = "logreg", k: int = 5,
                 lr: float = 0.5, epochs: int = 300, l2: float = 1e-3):
        assert mode in ("logreg", "knn")
        self.mode = mode
        self.k = k
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.W = None  # (dim, n_classes) для logreg
        self.b = None
        self.train_X = None  # для knn
        self.train_y = None

    def fit(self, samples: list[dict]) -> "BgeClassifier":
        texts = [s["text"] for s in samples]
        X = embed(texts)
        y = np.array([CLASSES.index(s["label"]) for s in samples])
        n, dim = X.shape
        n_cls = len(CLASSES)

        if self.mode == "knn":
            self.train_X, self.train_y = X, y
            return self

        # logreg: softmax regression, full-batch GD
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

    def predict_proba(self, text: str) -> dict:
        x = embed([text])[0]
        if self.mode == "knn":
            sims = self.train_X @ x  # cosine: векторы нормированы
            idx = np.argsort(-sims)[: self.k]
            weights = np.exp(sims[idx] * 10)  # температура
            proba = np.zeros(len(CLASSES))
            for i, w in zip(idx, weights):
                proba[self.train_y[i]] += w
            proba /= proba.sum()
        else:
            logits = x @ self.W + self.b
            logits -= logits.max()
            proba = np.exp(logits)
            proba /= proba.sum()
        return {c: float(proba[i]) for i, c in enumerate(CLASSES)}

    def predict(self, text: str) -> str:
        proba = self.predict_proba(text)
        return max(proba, key=proba.get)

    # ---------- персистентность головы ----------

    HEAD_PATH = BASE_DIR / "bge_head.npz"

    def save_head(self, path: Path = HEAD_PATH) -> None:
        """Сохраняет обученную logreg-голову (энкодер скачается сам с HF)."""
        if self.mode != "logreg" or self.W is None:
            raise RuntimeError("Сохранять можно только обученную logreg-голову")
        np.savez(path, W=self.W, b=self.b)

    @classmethod
    def load_head(cls, path: Path = HEAD_PATH) -> "BgeClassifier":
        model = cls(mode="logreg")
        data = np.load(path)
        model.W = data["W"]
        model.b = data["b"]
        return model


def train_production_head(samples: list[dict]) -> BgeClassifier:
    """Обучает logreg-голову на всех переданных примерах и сохраняет её."""
    model = BgeClassifier(mode="logreg")
    model.fit(samples)
    model.save_head()
    return model
