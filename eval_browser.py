#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Честный eval браузерной модели (MiniLM + logreg) на том же сплите,
что eval.py / eval_bge.py (сиды 42/43). Первый запуск скачает модель ~470 МБ.

Запуск: python eval_browser.py [--final]
  --final  после eval дообучить голову на ВСЕХ живых данных и сохранить
"""

import sys

import numpy as np

from browser_model import CLASSES, LogregHead, embed, load_living
from eval import stratified_split

TEST_RATIO = 0.25
VAL_RATIO = 0.20


def accuracy(head, X, y) -> float:
    pred = [int(np.argmax(head.predict_proba(x))) for x in X]
    return float(np.mean([p == t for p, t in zip(pred, y)]))


def main() -> None:
    living = load_living()
    test, rest = stratified_split(living, TEST_RATIO, seed=42)
    val, train_living = stratified_split(rest, VAL_RATIO, seed=43)
    print(f"train={len(train_living)}, val={len(val)}, test={len(test)}")

    print("Считаю эмбеддинги MiniLM (первый запуск скачает ~470 МБ)...")
    X_train = embed([s["text"] for s in train_living])
    X_val = embed([s["text"] for s in val])
    X_test = embed([s["text"] for s in test])
    y_train = np.array([CLASSES.index(s["label"]) for s in train_living])
    y_val = np.array([CLASSES.index(s["label"]) for s in val])
    y_test = np.array([CLASSES.index(s["label"]) for s in test])

    head = LogregHead()
    head.fit(X_train, y_train)
    print(f"\nMiniLM-logreg: val={accuracy(head, X_val, y_val):.1%} "
          f"TEST={accuracy(head, X_test, y_test):.1%}")
    print("(для сравнения на этом же сплите: BGE-m3-logreg TEST=79.0%, NB TEST=61.7%)")

    if "--final" in sys.argv:
        print("\nФинальное обучение на всех живых данных...")
        X_all = embed([s["text"] for s in living])
        y_all = np.array([CLASSES.index(s["label"]) for s in living])
        final = LogregHead()
        final.fit(X_all, y_all)
        final.save()
        print(f"Train accuracy: {accuracy(final, X_all, y_all):.1%}")
        print("Голова сохранена: browser_head.npz + browser_head.json (для JS)")


if __name__ == "__main__":
    main()
