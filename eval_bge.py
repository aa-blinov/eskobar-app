#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сравнение классификаторов на ОДНОМ И ТОМ ЖЕ живом holdout:
  - Naive Bayes (char trigrams)
  - BGE (deepvk/USER-bge-m3) + logreg
  - BGE (deepvk/USER-bge-m3) + kNN

Сплит идентичен eval.py (сиды 42/43), тест открывается один раз для всех.
Запуск: python eval_bge.py
"""

from eval import accuracy, load_json, stratified_split
from model import CLASSES, NaiveBayesClassifier

TEST_RATIO = 0.25
VAL_RATIO = 0.20


def main() -> None:
    living = load_json("manual_seed.json") + load_json("living_data.json")
    test, rest = stratified_split(living, TEST_RATIO, seed=42)
    val, train_living = stratified_split(rest, VAL_RATIO, seed=43)
    print(f"train={len(train_living)}, val={len(val)}, test={len(test)}\n")

    results = {}

    print("1) Naive Bayes (char trigrams)...")
    nb = NaiveBayesClassifier()
    nb.fit(train_living)
    results["NB"] = (accuracy(nb, val), accuracy(nb, test))

    print("2) BGE + logreg (подбор epochs/lr по validation)...")
    from bge_model import BgeClassifier
    best = None
    for epochs, lr in [(300, 0.5), (1000, 0.5), (2000, 0.5), (2000, 1.0), (4000, 1.0)]:
        m = BgeClassifier(mode="logreg", epochs=epochs, lr=lr)
        m.fit(train_living)
        acc = accuracy(m, val)
        print(f"   epochs={epochs} lr={lr}: val acc={acc:.1%}")
        if best is None or acc > best[0]:
            best = (acc, epochs, lr)
    _, best_epochs, best_lr = best
    print(f"   выбрана конфигурация: epochs={best_epochs}, lr={best_lr}")
    bge_lr = BgeClassifier(mode="logreg", epochs=best_epochs, lr=best_lr)
    bge_lr.fit(train_living)
    results["BGE-logreg"] = (accuracy(bge_lr, val), accuracy(bge_lr, test))

    print("3) BGE + kNN (эмбеддинги уже в кэше)...")
    bge_knn = BgeClassifier(mode="knn", k=5)
    bge_knn.fit(train_living)
    results["BGE-knn"] = (accuracy(bge_knn, val), accuracy(bge_knn, test))

    print("\n=== РЕЗУЛЬТАТЫ (один и тот же test) ===")
    print(f"{'модель':15} {'val':>7} {'TEST':>7}")
    for name, (v, t) in results.items():
        print(f"{name:15} {v:7.1%} {t:7.1%}")

    # Детальный разбор лучшей BGE-модели на test
    best_name = max((k for k in results if k.startswith("BGE")),
                    key=lambda k: results[k][0])
    best = bge_lr if best_name == "BGE-logreg" else bge_knn
    print(f"\nОшибки {best_name} на test:")
    mistakes = 0
    for s in test:
        pred = best.predict(s["text"])
        if pred != s["label"]:
            mistakes += 1
            print(f"  [{s['label']} -> {pred}] {s['text'][:75]}")
    print(f"всего ошибок: {mistakes} из {len(test)}")


if __name__ == "__main__":
    main()
