#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Реестр моделей: сканирует артефакты проекта и пишет models/registry.json.

Что сканируется:
  - models/<подпапка>/           (например models/e5-small-ft/ от
                                  finetune_encoder.py; metrics.json внутри —
                                  опционален, скрипт работает и без него,
                                  и без самой папки models/)
  - web/head*.json               (браузерные logreg-головы: mpnet, bge-m3, e5-small)
  - browser_head.json            (sync-копия дефолтной головы)
  - model.json                   (Naive Bayes)
  - bge_head.npz                 (серверная BGE-голова)

Для каждой модели в реестр попадают: имя, версия (sha256 содержимого),
метрики (accuracy/temperature из metrics.json или из JSON-голов), путь к
артефакту и дата (mtime файла, UTC).

Вывод детерминирован: одни и те же артефакты -> байт-в-байт тот же
registry.json (дата берётся из mtime артефактов, а не из текущего времени),
поэтому скрипт идемпотентен и безопасен для CI.

Запуск: python scripts/register_model.py
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = BASE_DIR / "models" / "registry.json"

# Ключи, которые считаются метриками, если встречаются в JSON артефакта.
METRIC_KEYS = (
    "accuracy",
    "test_accuracy",
    "val_accuracy",
    "train_accuracy",
    "frozen_logreg_test_accuracy",
    "temperature",
)

CHUNK = 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir(path: Path) -> str:
    """Хэш каталога: сортированный список 'отн.путь:хэш файла'."""
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(path).as_posix()
        h.update(f"{rel}:{sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest()


def mtime_iso(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dir_mtime_iso(path: Path) -> str:
    ts = max(p.stat().st_mtime for p in path.rglob("*") if p.is_file())
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def metrics_from_json(data: dict) -> dict:
    return {k: data[k] for k in METRIC_KEYS if k in data}


def entry(name, kind, artifact, version, date, metrics=None, base_model=None,
          classes=None, info=None):
    e = {
        "name": name,
        "kind": kind,
        "artifact": artifact,
        "version": version,
        "date": date,
        "metrics": metrics or {},
    }
    if base_model:
        e["base_model"] = base_model
    if classes:
        e["classes"] = classes
    if info:
        e["info"] = info
    return e


def scan_json_head(path: Path) -> dict:
    """Браузерная голова (web/head*.json, browser_head.json)."""
    rel = path.relative_to(BASE_DIR).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    return entry(
        name=rel.rsplit(".", 1)[0],
        kind="browser_logreg_head",
        artifact=rel,
        version=sha256_file(path)[:12],
        date=mtime_iso(path),
        metrics=metrics_from_json(data),
        base_model=data.get("model"),
        classes=data.get("classes"),
    )


def scan_nb_model(path: Path) -> dict:
    rel = path.relative_to(BASE_DIR).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    info = {}
    if "vocabulary" in data:
        info["vocabulary_size"] = len(data["vocabulary"])
    return entry(
        name=rel.rsplit(".", 1)[0],
        kind="naive_bayes",
        artifact=rel,
        version=sha256_file(path)[:12],
        date=mtime_iso(path),
        metrics=metrics_from_json(data),
        info=info,
    )


def scan_npz_head(path: Path) -> dict:
    """Серверная BGE-голова (bge_head.npz). numpy — опционален."""
    rel = path.relative_to(BASE_DIR).as_posix()
    info = {}
    try:
        import numpy as np
        with np.load(path) as z:
            info["arrays"] = {k: list(z[k].shape) for k in z.files}
    except Exception as exc:  # numpy отсутствует или файл битый — не роняем скан
        print(f"WARNING: не удалось прочитать {rel}: {exc}", file=sys.stderr)
    return entry(
        name=rel.rsplit(".", 1)[0],
        kind="server_logreg_head",
        artifact=rel,
        version=sha256_file(path)[:12],
        date=mtime_iso(path),
        info=info,
    )


def scan_model_dir(path: Path) -> dict:
    """Подпапка models/ (например models/e5-small-ft/); metrics.json опционален."""
    rel = path.relative_to(BASE_DIR).as_posix()
    metrics = {}
    base_model = None
    metrics_path = path / "metrics.json"
    if metrics_path.is_file():
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics = metrics_from_json(data)
            base_model = data.get("model")
        except (json.JSONDecodeError, OSError) as exc:
            print(f"WARNING: битый {metrics_path}: {exc}", file=sys.stderr)
    return entry(
        name=rel,
        kind="model_directory",
        artifact=rel + "/",
        version=sha256_dir(path)[:12],
        date=dir_mtime_iso(path),
        metrics=metrics,
        base_model=base_model,
    )


def collect() -> list:
    models = []

    # models/<подпапка>/ — включая models/e5-small-ft/ когда он появится.
    # Сама models/registry.json (вывод скрипта) пропускается.
    models_dir = BASE_DIR / "models"
    if models_dir.is_dir():
        for child in sorted(models_dir.iterdir()):
            if child.is_dir() and not child.name.startswith((".", "__")):
                models.append(scan_model_dir(child))

    # Браузерные головы.
    web_dir = BASE_DIR / "web"
    if web_dir.is_dir():
        for path in sorted(web_dir.glob("head*.json")):
            models.append(scan_json_head(path))
    browser_head = BASE_DIR / "browser_head.json"
    if browser_head.is_file():
        models.append(scan_json_head(browser_head))

    # Naive Bayes и серверная BGE-голова.
    nb_path = BASE_DIR / "model.json"
    if nb_path.is_file():
        models.append(scan_nb_model(nb_path))
    bge_path = BASE_DIR / "bge_head.npz"
    if bge_path.is_file():
        models.append(scan_npz_head(bge_path))

    models.sort(key=lambda e: e["name"])
    return models


def main() -> int:
    models = collect()
    registry = {"schema_version": 1, "models": models}

    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Реестр записан: {REGISTRY_PATH.relative_to(BASE_DIR).as_posix()} "
          f"({len(models)} моделей)")
    for e in models:
        metrics = ", ".join(f"{k}={v}" for k, v in e["metrics"].items()) or "нет метрик"
        print(f"  {e['name']:28} {e['version']}  {e['date']}  [{metrics}]")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
