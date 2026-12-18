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
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from eskobar import VERDICTS_ESCOBAR
from model import CLASSES, MODEL_PATH, NaiveBayesClassifier, load_or_train

BASE_DIR = Path(__file__).parent
INDEX_HTML = BASE_DIR / "index.html"
DATA_PATH = BASE_DIR / "train_data.json"

_model = None
_model_name: str = ""
_model_mtime: float = 0.0


def get_model():
    """Возвращает (model, name). Предпочтение — BGE-голова (deepvk/USER-bge-m3),
    если установлены зависимости и есть bge_head.npz; иначе Naive Bayes.
    Перезагружает с диска при изменении файла модели (hot-reload).

    ESCOBAR_FORCE_NB=1 принудительно включает Naive Bayes (тесты, отладка).
    Зависимости энкодера проверяются ДО выбора BGE: bge_model импортирует
    torch лениво (в get_encoder), поэтому без пробы сервер выбрал бы BGE
    и упал бы с 500 на первом predict в окружении без torch (CI)."""
    global _model, _model_name, _model_mtime

    bge_head = BASE_DIR / "bge_head.npz"
    force_nb = os.environ.get("ESCOBAR_FORCE_NB") == "1"
    if bge_head.exists() and not force_nb:
        try:
            import sentence_transformers  # noqa: F401  проба зависимостей энкодера
            from bge_model import BgeClassifier
            mtime = bge_head.stat().st_mtime
            if _model is None or _model_name != "bge-logreg" or mtime != _model_mtime:
                _model = BgeClassifier.load_head(bge_head)
                _model_name = "bge-logreg"
                _model_mtime = mtime
            return _model, _model_name
        except ImportError:
            pass  # torch/sentence-transformers не установлены — fallback на NB

    mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
    if _model is None or _model_name != "naive-bayes" or mtime != _model_mtime:
        _model = load_or_train(DATA_PATH, MODEL_PATH)
        _model_name = "naive-bayes"
        _model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
    return _model, _model_name


def classify_options(options: list[str]) -> dict:
    model, model_name = get_model()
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

    return {"results": results, "kind": kind, "title": title, "lines": lines,
            "model": model_name}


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
        path = urlparse(self.path).path  # query string (?demo=1) не ломает роутинг
        if path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/model":
            _, name = get_model()
            self._send(200, json.dumps({"model": name}).encode(),
                       "application/json; charset=utf-8")
            return
        rel = path.lstrip("/")
        target = (BASE_DIR / rel).resolve()
        if rel.startswith("assets/") and target.is_file() and str(target).startswith(str(BASE_DIR.resolve())):
            mime = self.MIME.get(target.suffix, "application/octet-stream")
            self._send(200, target.read_bytes(), mime)
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/classify":
                payload = self._read_json()
                options = [str(o).strip() for o in payload.get("options", []) if str(o).strip()]
                if len(options) < 2:
                    self._send(400, json.dumps({"error": "Нужно минимум 2 варианта"}).encode(),
                               "application/json; charset=utf-8")
                    return
                result = classify_options(options)
                self._send(200, json.dumps(result, ensure_ascii=False).encode(),
                           "application/json; charset=utf-8")
            elif path == "/api/feedback":
                payload = self._read_json()
                option = str(payload.get("option", "")).strip()
                label = str(payload.get("label", "")).strip()
                if not option or label not in CLASSES:
                    self._send(400, json.dumps({
                        "error": f"Нужны option и label из {CLASSES}"
                    }, ensure_ascii=False).encode(), "application/json; charset=utf-8")
                    return
                model, model_name = get_model()
                if model_name != "naive-bayes":
                    self._send(400, json.dumps({
                        "error": "Сейчас активна BGE-модель; онлайн-дообучение доступно "
                                 "для Naive Bayes. BGE-голова переобучается скриптом "
                                 "train_bge_head.py после добавления разметки в living_data.json"
                    }, ensure_ascii=False).encode(), "application/json; charset=utf-8")
                    return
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
    model, model_name = get_model()
    print(f"Активная модель: {model_name}")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Эскобар-ML-UIs: http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
