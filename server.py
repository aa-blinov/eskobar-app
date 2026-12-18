#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Веб-UIs для ML-классификатора теоремы Эскобара.
Запуск: python server.py [порт]   (по умолчанию 8777)

API:
  POST /api/classify  {options: [...]}           -> результаты с вероятностями
  POST /api/feedback  {option: "...", label: ...} -> онлайн-дообучение модели
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from eskobar import VERDICTS_ESCOBAR
from model import CLASSES, MODEL_PATH, NaiveBayesClassifier, load_or_train

BASE_DIR = Path(__file__).parent
INDEX_HTML = BASE_DIR / "index.html"
DATA_PATH = BASE_DIR / "train_data.json"

_model: NaiveBayesClassifier | None = None
_model_mtime: float = 0.0


def get_model() -> NaiveBayesClassifier:
    """Загружает модель; перезагружает с диска, если model.json изменился
    (например, дообучение через CLI --teach при работающем сервере)."""
    global _model, _model_mtime
    mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
    if _model is None or mtime != _model_mtime:
        _model = load_or_train(DATA_PATH, MODEL_PATH)
        _model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
    return _model


def classify_options(options: list[str]) -> dict:
    model = get_model()
    results = []
    for opt in options:
        proba = model.predict_proba(opt)
        label = max(proba, key=proba.get)
        results.append({
            "option": opt,
            "label": label,
            "score": round(proba["хуйня"] * 100),
            "proba": {c: round(proba[c] * 100, 1) for c in CLASSES},
        })

    huyna_count = sum(1 for r in results if r["label"] == "хуйня")
    good = [r for r in results if r["label"] == "норм"]

    if huyna_count == len(results):
        kind = "escobar"
        title = "СРАБАТЫВАЕТ ТЕОРЕМА ЭСКОБАРА"
        lines = VERDICTS_ESCOBAR
    elif good:
        best = min(good, key=lambda r: r["score"])
        kind = "choice"
        title = f"Наименьшая хуйня: {best['option']}"
        lines = ["Но помни: по теореме Эскобара всегда есть третий вариант."]
    else:
        kind = "meh"
        title = "Нормальных вариантов нет"
        lines = ["Рекомендуется добавить вариант 'ЭСКОБАР'."]

    return {"results": results, "kind": kind, "title": title, "lines": lines}


class Handler(BaseHTTPRequestHandler):
    MIME = {".woff2": "font/woff2", ".css": "text/css; charset=utf-8"}

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
            return
        rel = self.path.lstrip("/")
        target = (BASE_DIR / rel).resolve()
        if rel.startswith("assets/") and target.is_file() and str(target).startswith(str(BASE_DIR.resolve())):
            mime = self.MIME.get(target.suffix, "application/octet-stream")
            self._send(200, target.read_bytes(), mime)
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        try:
            if self.path == "/api/classify":
                payload = self._read_json()
                options = [str(o).strip() for o in payload.get("options", []) if str(o).strip()]
                if len(options) < 2:
                    self._send(400, json.dumps({"error": "Нужно минимум 2 варианта"}).encode(),
                               "application/json; charset=utf-8")
                    return
                result = classify_options(options)
                self._send(200, json.dumps(result, ensure_ascii=False).encode(),
                           "application/json; charset=utf-8")
            elif self.path == "/api/feedback":
                payload = self._read_json()
                option = str(payload.get("option", "")).strip()
                label = str(payload.get("label", "")).strip()
                if not option or label not in CLASSES:
                    self._send(400, json.dumps({
                        "error": f"Нужны option и label из {CLASSES}"
                    }, ensure_ascii=False).encode(), "application/json; charset=utf-8")
                    return
                model = get_model()
                model.partial_fit(option, label)  # онлайн-дообучение
                model.save(MODEL_PATH)            # персистим
                self._send(200, json.dumps({
                    "ok": True,
                    "message": f"Модель дообучена: {option!r} -> {label}",
                    "docs": dict(model.class_doc_counts),
                }, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception as exc:  # noqa: BLE001
            self._send(500, json.dumps({"error": str(exc)}, ensure_ascii=False).encode(),
                       "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:
        pass  # тише в консоли


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8777
    model = get_model()
    print(f"Модель: документов по классам: {dict(model.class_doc_counts)}, "
          f"словарь: {len(model.vocabulary)} признаков")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Эскобар-ML-UIs: http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
