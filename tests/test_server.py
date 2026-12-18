"""Integration tests for the stdlib server. Runs on the NB fallback (no torch)."""

import json
import threading
import urllib.request

import pytest

import server


@pytest.fixture(scope="module")
def base_url():
    # Force the pure-Python fallback even on machines with torch installed.
    server.get_model()
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()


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
