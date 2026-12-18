"""Tests for the numpy logreg head used by all embedding backends."""

import json

import numpy as np
import pytest

from browser_model import CLASSES, LogregHead


def _toy_data():
    rng = np.random.default_rng(0)
    centers = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    X, y = [], []
    for cls in range(3):
        X.append(centers[cls] + rng.normal(0, 0.05, (40, 2)))
        y += [cls] * 40
    X = np.vstack(X).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X, np.array(y)


def test_logreg_learns_separable_data():
    X, y = _toy_data()
    head = LogregHead(epochs=500).fit(X, y)
    pred = [int(np.argmax(head.predict_proba(x))) for x in X]
    assert np.mean([p == t for p, t in zip(pred, y)]) > 0.95


def test_proba_sums_to_one():
    X, y = _toy_data()
    head = LogregHead(epochs=100).fit(X, y)
    p = head.predict_proba(X[0])
    assert abs(float(p.sum()) - 1.0) < 1e-5
    assert len(p) == len(CLASSES)


def test_save_load_roundtrip(tmp_path, monkeypatch):
    X, y = _toy_data()
    head = LogregHead(epochs=100).fit(X, y)
    monkeypatch.setattr("browser_model.HEAD_NPZ", tmp_path / "h.npz")
    monkeypatch.setattr("browser_model.HEAD_JSON", tmp_path / "h.json")
    head.save()
    loaded = LogregHead.load()
    assert np.allclose(loaded.W, head.W)
    assert np.allclose(loaded.b, head.b)
    payload = json.loads((tmp_path / "h.json").read_text(encoding="utf-8"))
    assert payload["classes"] == CLASSES
    assert len(payload["W"]) == X.shape[1]
    assert len(payload["W"][0]) == len(CLASSES)


def test_web_heads_are_valid_and_match_models():
    """The three shipped browser heads must match their model dimensions."""
    from pathlib import Path
    base = Path(__file__).parent.parent / "web"
    expected = {"head_tiny.json": 384, "head.json": 768, "head_bge_m3.json": 1024}
    for name, dim in expected.items():
        payload = json.loads((base / name).read_text(encoding="utf-8"))
        assert payload["classes"] == CLASSES, name
        assert len(payload["W"]) == dim, name
        assert len(payload["W"][0]) == len(CLASSES), name
        assert len(payload["b"]) == len(CLASSES), name
        flat = [v for row in payload["W"] for v in row] + payload["b"]
        assert all(np.isfinite(v) for v in flat), name


def test_web_page_uses_q8_dtype_not_ignored_flag():
    """Regression: v4 ignores quantized:true and silently downloads fp32."""
    from pathlib import Path
    html = (Path(__file__).parent.parent / "web" / "index.html").read_text(encoding="utf-8")
    assert "dtype: 'q8'" in html
    assert "quantized: true" not in html


def test_web_heads_are_calibrated():
    """calibrate_heads.py writes a temperature into every browser head."""
    from pathlib import Path
    base = Path(__file__).parent.parent / "web"
    for name in ("head_tiny.json", "head.json", "head_bge_m3.json"):
        payload = json.loads((base / name).read_text(encoding="utf-8"))
        T = payload.get("temperature")
        assert T is not None, f"{name} missing temperature"
        assert 0.1 < T <= 5.0, f"{name} implausible temperature {T}"


def test_logreg_head_applies_temperature():
    X, y = _toy_data()
    head = LogregHead(epochs=100).fit(X, y)
    head.T = 2.0
    p_hot = head.predict_proba(X[0])
    head.T = 1.0
    p_cold = head.predict_proba(X[0])
    # Higher temperature -> flatter distribution.
    assert p_hot.max() <= p_cold.max() + 1e-6
