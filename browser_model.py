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
        """Предпочитает HEAD_JSON — он синхронизирован с web/head.json
        (train_all.py). npz служит fallback'ом; исторически npz мог
        устареть (другая модель/без температуры), см. AGENTS.md."""
        if HEAD_JSON.exists():
            payload = json.loads(HEAD_JSON.read_text(encoding="utf-8"))
            head = cls()
            head.W = np.array(payload["W"], dtype=np.float32)
            head.b = np.array(payload["b"], dtype=np.float32)
            head.T = float(payload.get("temperature", 1.0))
            return head
        data = np.load(HEAD_NPZ)
        head = cls()
        head.W = data["W"]
        head.b = data["b"]
        head.T = float(data["T"]) if "T" in data.files else 1.0
        return head


class MLPHead:
    """MLP-голова: dim -> hidden -> 3, ReLU, full-batch Adam на numpy.

    Та же идея что LogregHead, но с нелинейностью. Веса экспортируются
    в JSON (ключ head_type="mlp") и считаются в браузере в classifyWithHead.
    """

    def __init__(self, hidden: int = 64, lr: float = 0.02, epochs: int = 3000,
                 l2: float = 1e-4, seed: int = 42):
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.T = 1.0  # temperature scaling (calibrate_heads.py)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None, patience: int = 300) -> "MLPHead":
        """Full-batch Adam. Если передан val-сплит — early stopping по val loss
        (веса лучшей эпохи восстанавливаются, номер эпохи в self.best_epoch_)."""
        n, dim = X.shape
        n_cls = len(CLASSES)
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / dim), (dim, self.hidden)).astype(np.float32)
        self.b1 = np.zeros(self.hidden, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / self.hidden), (self.hidden, n_cls)).astype(np.float32)
        self.b2 = np.zeros(n_cls, dtype=np.float32)
        Y = np.eye(n_cls, dtype=np.float32)[y]
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_adam, b2_adam, eps = 0.9, 0.999, 1e-8
        best_loss, best_epoch, best_params, bad = np.inf, 0, None, 0
        self.best_epoch_ = self.epochs
        for t in range(1, self.epochs + 1):
            h_pre = X @ self.W1 + self.b1
            h = np.maximum(h_pre, 0)
            logits = h @ self.W2 + self.b2
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            dlogits = (P - Y) / n
            dW2 = h.T @ dlogits + self.l2 * self.W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ self.W2.T
            dh[h_pre <= 0] = 0
            dW1 = X.T @ dh + self.l2 * self.W1
            db1 = dh.sum(axis=0)
            for i, g in enumerate([dW1, db1, dW2, db2]):
                m[i] = b1_adam * m[i] + (1 - b1_adam) * g
                v[i] = b2_adam * v[i] + (1 - b2_adam) * g * g
                m_hat = m[i] / (1 - b1_adam ** t)
                v_hat = v[i] / (1 - b2_adam ** t)
                params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
            if X_val is not None:
                z = self.logits(X_val)
                z -= z.max(axis=1, keepdims=True)
                logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
                val_loss = float(-logp[np.arange(len(y_val)), y_val].mean())
                if val_loss < best_loss - 1e-6:
                    best_loss, best_epoch, bad = val_loss, t, 0
                    best_params = [p.copy() for p in params]
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_params is not None:
            for p, bp in zip(params, best_params):
                p[...] = bp
            self.best_epoch_ = best_epoch
        return self

    def logits(self, x: np.ndarray) -> np.ndarray:
        """x: (dim,) или (n, dim) -> logits (3,) или (n, 3). Без температуры."""
        h = np.maximum(x @ self.W1 + self.b1, 0)
        return h @ self.W2 + self.b2

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x) / self.T
        z = z - z.max(axis=-1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=-1, keepdims=True)

    def save(self, json_path, npz_path=None) -> None:
        if npz_path is not None:
            np.savez(npz_path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                     T=np.float32(self.T))
        Path(json_path).write_text(json.dumps({
            "model": MODEL_NAME,
            "classes": CLASSES,
            "head_type": "mlp",
            "hidden": self.hidden,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "temperature": self.T,
        }) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, json_path) -> "MLPHead":
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        head = cls(hidden=payload.get("hidden", 64))
        head.W1 = np.array(payload["W1"], dtype=np.float32)
        head.b1 = np.array(payload["b1"], dtype=np.float32)
        head.W2 = np.array(payload["W2"], dtype=np.float32)
        head.b2 = np.array(payload["b2"], dtype=np.float32)
        head.T = float(payload.get("temperature", 1.0))
        return head


def load_living() -> list[dict]:
    seed = json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
    living = json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    return seed + living
