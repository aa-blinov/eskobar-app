"""Tests for the numpy logreg head used by all embedding backends."""

import json

import numpy as np
import pytest

from browser_model import CLASSES, LogregHead, MLPHead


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


def test_mlp_learns_separable_data():
    X, y = _toy_data()
    head = MLPHead(hidden=8, epochs=2000).fit(X, y)
    pred = head.predict_proba(X).argmax(axis=1)
    assert np.mean(pred == y) > 0.95


def test_mlp_proba_sums_to_one_and_temperature_flattens():
    X, y = _toy_data()
    head = MLPHead(hidden=8, epochs=500).fit(X, y)
    p = head.predict_proba(X[0])
    assert abs(float(p.sum()) - 1.0) < 1e-5
    head.T = 2.0
    p_hot = head.predict_proba(X[0])
    head.T = 1.0
    p_cold = head.predict_proba(X[0])
    assert p_hot.max() <= p_cold.max() + 1e-6


def test_mlp_save_load_roundtrip(tmp_path):
    X, y = _toy_data()
    head = MLPHead(hidden=8, epochs=500).fit(X, y)
    head.T = 0.7
    path = tmp_path / "mlp.json"
    head.save(path)
    loaded = MLPHead.load(path)
    assert np.allclose(loaded.predict_proba(X), head.predict_proba(X), atol=1e-5)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["head_type"] == "mlp"
    assert payload["classes"] == CLASSES
    assert len(payload["W1"]) == X.shape[1]
    assert len(payload["W1"][0]) == payload["hidden"]
    assert len(payload["W2"]) == payload["hidden"]
    assert len(payload["W2"][0]) == len(CLASSES)


def test_mlp_early_stopping_restores_best_epoch():
    X, y = _toy_data()
    head = MLPHead(hidden=8, epochs=5000, lr=0.5)
    head.fit(X, y, X, y, patience=50)
    assert 1 <= head.best_epoch_ <= 5000


def test_web_mlp_heads_are_valid_and_calibrated():
    """The three shipped MLP heads must match model dims and carry temperature."""
    from pathlib import Path
    base = Path(__file__).parent.parent / "web"
    expected = {"head_tiny_mlp.json": 384, "head_mlp.json": 768, "head_bge_m3_mlp.json": 1024}
    for name, dim in expected.items():
        payload = json.loads((base / name).read_text(encoding="utf-8"))
        assert payload["head_type"] == "mlp", name
        assert payload["classes"] == CLASSES, name
        assert len(payload["W1"]) == dim, name
        hidden = payload["hidden"]
        assert len(payload["W1"][0]) == hidden, name
        assert len(payload["W2"]) == hidden, name
        assert len(payload["W2"][0]) == len(CLASSES), name
        assert len(payload["b2"]) == len(CLASSES), name
        T = payload.get("temperature")
        assert T is not None and 0.1 < T <= 5.0, f"{name} bad temperature {T}"
        flat = ([v for row in payload["W1"] for v in row] + payload["b1"]
                + [v for row in payload["W2"] for v in row] + payload["b2"])
        assert all(np.isfinite(v) for v in flat), name


def test_browser_head_artifacts_stay_in_sync():
    """Regression: browser_head.json/.npz must match the calibrated web/head.json.

    Historically the npz was left over from a different model (384-d, no
    temperature) while the json was re-synced — LogregHead.load() then
    served a stale head. train_all.py now syncs both AFTER calibration.
    """
    from pathlib import Path
    base = Path(__file__).parent.parent
    web = json.loads((base / "web" / "head.json").read_text(encoding="utf-8"))
    local = json.loads((base / "browser_head.json").read_text(encoding="utf-8"))
    assert local["model"] == web["model"]
    assert len(local["W"]) == len(web["W"])
    assert local.get("temperature") == web.get("temperature")
    data = np.load(base / "browser_head.npz")
    assert data["W"].shape == (len(web["W"]), len(CLASSES))
    assert np.allclose(data["W"], np.array(web["W"], dtype=np.float32))
    assert abs(float(data["T"]) - float(web["temperature"])) < 1e-5
    # LogregHead.load() must serve the same head (json-preferred).
    from browser_model import LogregHead
    head = LogregHead.load()
    assert head.W.shape == (len(web["W"]), len(CLASSES))
    assert abs(head.T - float(web["temperature"])) < 1e-5
