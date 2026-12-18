#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Переобучение BGE-головы (logreg поверх deepvk/USER-bge-m3) на всех живых данных.

Запускать после добавления разметки в manual_seed.json / living_data.json:
    python train_bge_head.py

Первый запуск скачает энкодер ~1.4 ГБ с HuggingFace; эмбеддинги кэшируются
в embeddings_cache.npz, поэтому повторные запуски быстрые.
Сервер подхватит новую голову автоматически (hot-reload по mtime).
"""

import json
from pathlib import Path

from bge_model import BgeClassifier

BASE_DIR = Path(__file__).parent


def main() -> None:
    samples = (
        json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
        + json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    )
    print(f"Обучаю BGE-голову на {len(samples)} живых примерах...")
    model = BgeClassifier(mode="logreg", epochs=2000, lr=1.0)
    model.fit(samples)
    model.save_head()

    correct = sum(1 for s in samples if model.predict(s["text"]) == s["label"])
    print(f"Готова. Train accuracy: {correct / len(samples):.1%}")
    print("Голова сохранена в bge_head.npz — сервер подхватит её без перезапуска.")


if __name__ == "__main__":
    main()
