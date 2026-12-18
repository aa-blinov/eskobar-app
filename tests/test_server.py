"""Integration tests for the stdlib server. Runs on the NB fallback (no torch)."""

import json
import threading
import urllib.request

import pytest

import server


@pytest.fixture(scope="module")
def base_url():
    # Force the pure-Python fallback even on machines with torch installed
    # (ESCOBAR_FORCE_NB is honored by server.get_model). Without this the
    # test result would depend on the environment: with torch the server
    # picks BGE, without torch it used to pick BGE too and then 500 on the
    # first predict (lazy torch import in bge_model.get_encoder).
    import os
    prev = os.environ.get("ESCOBAR_FORCE_NB")
    os.environ["ESCOBAR_FORCE_NB"] = "1"
    server._model = None  # сброс кэша, если get_model вызывался раньше
    server.get_model()
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    if prev is None:
        os.environ.pop("ESCOBAR_FORCE_NB", None)
    else:
        os.environ["ESCOBAR_FORCE_NB"] = prev


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read().decode("utf-8")


def _post(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_index_and_demo_query_route(base_url):
    """Regression: query strings used to break routing (/?demo=1 -> 404)."""
    for suffix in ("/", "/?demo=1"):
        status, body = _get(base_url + suffix)
        assert status == 200
        assert "Эскобар" in body or "Escobar" in body  # RU server UI / EN web build


def test_api_model(base_url):
    status, body = _get(base_url + "/api/model")
    assert status == 200
    assert json.loads(body)["model"] in ("naive-bayes", "bge-logreg")


def test_classify_happy_path(base_url):
    status, payload = _post(base_url + "/api/classify", {
        "options": ["чистый элегантный код с тестами", "легаси монолит на костылях"],
    })
    assert status == 200
    assert len(payload["results"]) == 2
    assert payload["kind"] in ("escobar", "choice", "meh")
    for r in payload["results"]:
        assert abs(sum(r["proba"].values()) - 100) < 1.0


def test_classify_requires_two_options(base_url):
    status, payload = _post(base_url + "/api/classify", {"options": ["один"]})
    assert status == 400
    assert "error" in payload


def test_unknown_routes_404(base_url):
    import urllib.error
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(base_url + "/nonexistent")
    assert exc.value.code == 404


def test_get_model_falls_back_to_nb_without_encoder_deps(monkeypatch):
    """Regression (CI runs without torch): get_model must not pick the BGE
    path when sentence_transformers is missing. bge_model imports torch
    lazily inside get_encoder(), so the old code selected BGE (head loads
    fine on numpy) and then crashed with a 500 on the first predict."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers" or name.startswith("sentence_transformers."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delenv("ESCOBAR_FORCE_NB", raising=False)
    monkeypatch.setattr(server, "_model", None)
    monkeypatch.setattr(server, "_model_name", "")
    model, name = server.get_model()
    assert name == "naive-bayes"
    proba = model.predict_proba("легаси монолит на костылях")
    assert abs(sum(proba.values()) - 1.0) < 1e-5
