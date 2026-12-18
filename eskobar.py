#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Теорема (аксиома) Эскобара — CLI-классификатор. ML-версия.

Классификатор: Multinomial Naive Bayes (word + char n-grams), обучается
на train_data.json, дообучается командой --teach, модель хранится в model.json.

Использование:
    python eskobar.py "вариант A" "вариант B" ["вариант C" ...]
    python eskobar.py                    # интерактивный режим
    python eskobar.py --train            # переобучить модель с нуля
    python eskobar.py --teach "текст" норм|так себе|хуйня   # дообучить
    python eskobar.py --bge A B          # BGE-модель (deepvk/USER-bge-m3 + logreg)
    python eskobar.py --legacy A B       # старая эвристика без ML
    python eskobar.py --help

Код выхода:
    0 — выбор сделан (найден не-хуйня вариант)
    1 — сработала теорема Эскобара (все варианты — хуйня)
    2 — ошибка использования
"""

import hashlib
import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "train_data.json"

from model import CLASSES, MODEL_PATH, NaiveBayesClassifier, load_or_train

VERDICTS_ESCOBAR = [
    "Шо то хуйня, шо это хуйня.",
    "Вот это обе хуйни такие, шо я, бля, ебал ее маму в рот.",
    "Двух вариантов недостаточно. Добавляем третий — ЭСКОБАР.",
]

_model: NaiveBayesClassifier | None = None
_bge_model = None
_use_bge = False


def get_model() -> NaiveBayesClassifier:
    global _model
    if _model is None:
        _model = load_or_train(DATA_PATH, MODEL_PATH)
    return _model


def get_bge_model():
    """BGE-голова (deepvk/USER-bge-m3 + logreg), ленивая загрузка."""
    global _bge_model
    if _bge_model is None:
        from bge_model import BgeClassifier
        _bge_model = BgeClassifier.load_head(BASE_DIR / "bge_head.npz")
    return _bge_model


# ---------- ML-классификатор (основной) ----------

def ml_proba(text: str) -> dict:
    if _use_bge:
        return get_bge_model().predict_proba(text)
    return get_model().predict_proba(text)


def ml_label(text: str) -> str:
    proba = ml_proba(text)
    return max(proba, key=proba.get)


def ml_score(text: str) -> int:
    """Хуйневость 0..100 = P('хуйня') * 100."""
    return round(ml_proba(text)["хуйня"] * 100)


# ---------- Legacy-эвристика (--legacy) ----------

HUYNA_WORDS = {
    "хуйня", "хуета", "пиздец", "бля", "ебал", "говно", "дерьмо",
    "плохо", "ужас", "кошмар", "отстой", "лаг", "баг", "багованный",
    "сломано", "не работает", "дорого", "сложно", "больно", "страшно",
    "жуть", "мерзко", "гнилой", "протухший", "дедлайн", "легаси",
    "монолит", "костыль", "велосипед", "хардкод",
}
GOOD_WORDS = {
    "хорошо", "отлично", "норм", "красиво", "быстро", "просто",
    "надежно", "чисто", "элегантно", "люблю", "лучше", "кайф",
}


def legacy_huynometer(text: str) -> int:
    lowered = text.lower()
    words = set(re.findall(r"[a-zа-яё]+", lowered, re.IGNORECASE))
    score = 50
    score += 15 * len(words & HUYNA_WORDS)
    score -= 15 * len(words & GOOD_WORDS)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    score += digest[0] % 41 - 20
    if len(text) < 10:
        score += 10
    return max(0, min(100, score))


def legacy_classify(text: str) -> str:
    score = legacy_huynometer(text)
    if score >= 70:
        return "хуйня"
    if score >= 40:
        return "так себе"
    return "норм"


# ---------- Вердикт ----------

def verdict(options: list[str], legacy: bool = False) -> int:
    score_fn = legacy_huynometer if legacy else ml_score
    label_fn = legacy_classify if legacy else ml_label

    print("=" * 60)
    if legacy:
        mode = " (legacy)"
    elif _use_bge:
        mode = " (BGE: deepvk/USER-bge-m3 + logreg)"
    else:
        mode = " (ML: Naive Bayes)"
    print("  КЛАССИФИКАТОР ТЕОРЕМЫ ЭСКОБАРА" + mode)
    print("=" * 60)

    results = []
    for i, opt in enumerate(options, 1):
        score = score_fn(opt)
        label = label_fn(opt)
        results.append((opt, score, label))
        bar = "█" * (score // 5) + "░" * (20 - score // 5)
        extra = ""
        if not legacy:
            proba = ml_proba(opt)
            extra = "  " + " ".join(f"{c}={proba[c]*100:.0f}%" for c in CLASSES)
        print(f"  [{i}] {opt!r:<38} {bar} {score:>3}/100 — {label}{extra}")

    print("-" * 60)

    huyna_count = sum(1 for _, _, label in results if label == "хуйня")
    good = [(opt, score) for opt, score, label in results if label == "норм"]

    if huyna_count == len(results):
        for line in VERDICTS_ESCOBAR:
            print(f"  {line}")
        print(f"  >>> Третий вариант: ЭСКОБАР (exit 1)")
        print("=" * 60)
        return 1

    if good:
        best = min(good, key=lambda x: x[1])
        print(f"  Хуйня отсеяна. Наименьшая хуйня: {best[0]!r} ({best[1]}/100)")
        print(f"  Но помни: по теореме Эскобара всегда есть третий вариант.")
        print("=" * 60)
        return 0

    if huyna_count:
        print(f"  Хуйни: {huyna_count} из {len(results)}, а нормальных вариантов нет.")
    else:
        print("  Все варианты — так себе. Это уже похоже на Эскобара...")
    print("  >>> Рекомендуется добавить вариант 'ЭСКОБАР'.")
    print("=" * 60)
    return 1


# ---------- Команды ----------

def cmd_train() -> int:
    samples = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    model = NaiveBayesClassifier()
    model.fit(samples)
    model.save(MODEL_PATH)
    print(f"Модель обучена с нуля: {len(samples)} примеров, "
          f"{len(model.vocabulary)} признаков, сохранена в {MODEL_PATH.name}")
    print(f"Документов по классам: {dict(model.class_doc_counts)}")
    return 0


def cmd_teach(text: str, label: str) -> int:
    if label not in CLASSES:
        print(f"Метка должна быть одной из: {CLASSES}", file=sys.stderr)
        return 2
    model = get_model()
    before = model.predict_proba(text)
    model.partial_fit(text, label)
    model.save(MODEL_PATH)
    after = model.predict_proba(text)
    print(f"Дообучено: {text!r} -> {label}")
    print(f"  было: { {c: round(before[c]*100) for c in CLASSES} }")
    print(f"  стало: { {c: round(after[c]*100) for c in CLASSES} }")
    return 0


def interactive(legacy: bool = False) -> int:
    print("Интерактивный режим. Введи варианты (пустая строка — конец).")
    options = []
    while True:
        try:
            line = input(f"  Вариант {len(options) + 1}: ").strip()
        except EOFError:
            break
        if not line:
            break
        options.append(line)
    if len(options) < 2:
        print("Нужно минимум 2 варианта — иначе теорема не сработает.", file=sys.stderr)
        return 2
    return verdict(options, legacy=legacy)


def main(argv: list[str]) -> int:
    global _use_bge
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return 0
    if "--train" in argv:
        return cmd_train()
    if "--teach" in argv:
        idx = argv.index("--teach")
        rest = [a for a in argv[idx + 1:] if a]
        if len(rest) < 2:
            print('Использование: --teach "текст" метка', file=sys.stderr)
            return 2
        return cmd_teach(rest[0], rest[1])
    legacy = "--legacy" in argv
    _use_bge = "--bge" in argv
    args = [a for a in argv if a not in ("--legacy", "--bge")]
    if not args:
        return interactive(legacy=legacy)
    if len(args) < 2:
        print("Нужно минимум 2 варианта — иначе теорема не сработает.", file=sys.stderr)
        return 2
    return verdict(args, legacy=legacy)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main(sys.argv[1:]))
