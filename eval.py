#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Честная оценка ML-классификатора Эскобара + подбор гиперпараметров.

Методология:
  - Живые данные (manual_seed + living_data) делятся стратифицированно:
      25% TEST    — открывается ОДИН раз в самом конце
      20% от остатка VALIDATION — для подбора гиперпараметров
      остальное   — TRAIN
  - Синтетика используется только в TRAIN, её доля — гиперпараметр.
  - living_repeat — сколько раз повторить живые примеры в train (веса).
  - Подбор идёт по validation, финальный отчёт — по test.

Запуск: python eval.py
"""

import json
import random
from pathlib import Path

from model import CLASSES, NaiveBayesClassifier

BASE_DIR = Path(__file__).parent
TEST_RATIO = 0.25
VAL_RATIO = 0.20


def load_json(name: str) -> list[dict]:
    return json.loads((BASE_DIR / name).read_text(encoding="utf-8"))


def stratified_split(samples: list[dict], ratio: float, seed: int):
    rng = random.Random(seed)
    a, b = [], []
    for cls in CLASSES:
        group = [s for s in samples if s["label"] == cls]
        rng.shuffle(group)
        n = max(1, round(len(group) * ratio))
        a.extend(group[:n])
        b.extend(group[n:])
    return a, b


def accuracy(model, samples) -> float:
    correct = sum(1 for s in samples if model.predict(s["text"]) == s["label"])
    return correct / len(samples)


def build_train(train_living, synth, synth_ratio, living_repeat):
    n_synth = round(len(synth) * synth_ratio)
    rng = random.Random(7)
    synth_sample = rng.sample(synth, min(n_synth, len(synth)))
    train = train_living * living_repeat + synth_sample
    rng.shuffle(train)
    return train


def main() -> None:
    living = load_json("manual_seed.json") + load_json("living_data.json")
    all_data = load_json("train_data.json")
    living_keys = {s["text"].lower().strip() for s in living}
    synth = [s for s in all_data if s["text"].lower().strip() not in living_keys]

    test, rest = stratified_split(living, TEST_RATIO, seed=42)
    val, train_living = stratified_split(rest, VAL_RATIO, seed=43)
    print(f"living={len(living)} -> train={len(train_living)}, val={len(val)}, test={len(test)}")
    print(f"synth available: {len(synth)}\n")

    # --- Подбор гиперпараметров на VALIDATION ---
    print("Grid search на validation:")
    best = None
    for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
        for repeat in (1, 2, 3):
            train = build_train(train_living, synth, ratio, repeat)
            model = NaiveBayesClassifier()
            model.fit(train)
            acc = accuracy(model, val)
            print(f"  synth_ratio={ratio:.2f} living_repeat={repeat} -> val acc={acc:.1%}")
            if best is None or acc > best[0]:
                best = (acc, ratio, repeat)

    _, best_ratio, best_repeat = best
    print(f"\nЛучшие гиперпараметры: synth_ratio={best_ratio}, living_repeat={best_repeat}")

    # --- Финальный фит и ОДИН отчёт на TEST ---
    train = build_train(train_living, synth, best_ratio, best_repeat)
    model = NaiveBayesClassifier()
    model.fit(train)

    acc = accuracy(model, test)
    print(f"\n=== ФИНАЛЬНЫЙ ЧЕСТНЫЙ TEST (открыт один раз) ===")
    print(f"test acc: {acc:.1%}  ({len(test)} живых примеров)")

    confusion = {c: {p: 0 for p in CLASSES} for c in CLASSES}
    mistakes = []
    for s in test:
        pred = model.predict(s["text"])
        confusion[s["label"]][pred] += 1
        if pred != s["label"]:
            mistakes.append((s["text"], s["label"], pred))
    print("Confusion (строка=истина, столбец=предсказание):")
    print("           ", CLASSES)
    for c in CLASSES:
        print(f"{c:10}", [confusion[c][p] for p in CLASSES])
    print(f"\nОшибки ({len(mistakes)}):")
    for text, truth, pred in mistakes[:12]:
        print(f"  [{truth} -> {pred}] {text[:80]}")


if __name__ == "__main__":
    main()
