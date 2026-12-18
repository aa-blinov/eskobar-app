#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ML-ядро классификатора теоремы Эскобара.

Multinomial Naive Bayes на pure Python (без зависимостей):
  - признаки: word unigrams/bigrams + char trigrams (работает с русской морфологией)
  - сглаживание Лапласа (alpha)
  - обучение с нуля (fit) и онлайн-дообучение (partial_fit)
  - персистентность: save/load в JSON
  - predict_proba возвращает распределение вероятностей по классам

Классы: "норм", "так себе", "хуйня".
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["норм", "так себе", "хуйня"]
MODEL_PATH = Path(__file__).parent / "model.json"

_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def extract_features(text: str) -> Counter:
    """Мешок признаков: word 1-2 grams + char 3-grams."""
    text = text.lower().strip()
    feats = Counter()

    words = _WORD_RE.findall(text)
    for w in words:
        feats[f"w:{w}"] += 1
    for a, b in zip(words, words[1:]):
        feats[f"b:{a}_{b}"] += 1

    # Char trigrams по «сжатому» тексту — ловят морфологию («хуйн*» и т.п.)
    squashed = re.sub(r"\s+", "", text)
    padded = f"^{squashed}$"
    for i in range(len(padded) - 2):
        feats[f"c:{padded[i:i + 3]}"] += 1

    return feats


class NaiveBayesClassifier:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_doc_counts: Counter = Counter()      # документов на класс
        self.class_feature_counts: dict = defaultdict(Counter)  # класс -> {feature: count}
        self.class_total_features: Counter = Counter()   # класс -> сумма count
        self.vocabulary: set = set()
        self.trained = False

    # ---------- обучение ----------

    def partial_fit(self, text: str, label: str) -> None:
        """Онлайн-дообучение на одном примере."""
        if label not in CLASSES:
            raise ValueError(f"Неизвестный класс: {label!r}. Допустимы: {CLASSES}")
        feats = extract_features(text)
        self.class_doc_counts[label] += 1
        for f, n in feats.items():
            self.class_feature_counts[label][f] += n
            self.class_total_features[label] += n
            self.vocabulary.add(f)
        self.trained = True

    def fit(self, samples: list[dict]) -> None:
        """Полное обучение с нуля. samples: [{'text': ..., 'label': ...}, ...]"""
        self.__init__(alpha=self.alpha)
        for s in samples:
            self.partial_fit(s["text"], s["label"])

    # ---------- инференс ----------

    def predict_proba(self, text: str) -> dict:
        """Возвращает {класс: вероятность} — нормированное распределение."""
        if not self.trained:
            raise RuntimeError("Модель не обучена")
        feats = extract_features(text)
        total_docs = sum(self.class_doc_counts.values())
        n_vocab = max(len(self.vocabulary), 1)

        log_probs = {}
        for cls in CLASSES:
            # log P(cls)
            log_p = math.log((self.class_doc_counts[cls] + self.alpha) /
                             (total_docs + self.alpha * len(CLASSES)))
            denom = self.class_total_features[cls] + self.alpha * n_vocab
            counts = self.class_feature_counts[cls]
            for f, n in feats.items():
                # log P(f|cls) с сглаживанием Лапласа
                log_p += n * math.log((counts.get(f, 0) + self.alpha) / denom)
            log_probs[cls] = log_p

        # softmax в вероятности
        max_log = max(log_probs.values())
        exps = {c: math.exp(lp - max_log) for c, lp in log_probs.items()}
        z = sum(exps.values())
        return {c: exps[c] / z for c in CLASSES}

    def predict(self, text: str) -> str:
        proba = self.predict_proba(text)
        return max(proba, key=proba.get)

    def score(self, text: str) -> int:
        """Хуйневость 0..100 = P('хуйня') * 100 — для шкал и обратной совместимости."""
        return round(self.predict_proba(text)["хуйня"] * 100)

    # ---------- персистентность ----------

    def save(self, path: Path = MODEL_PATH) -> None:
        data = {
            "alpha": self.alpha,
            "class_doc_counts": dict(self.class_doc_counts),
            "class_feature_counts": {c: dict(fc) for c, fc in self.class_feature_counts.items()},
            "class_total_features": dict(self.class_total_features),
            "vocabulary": sorted(self.vocabulary),
            "trained": self.trained,
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "NaiveBayesClassifier":
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls(alpha=data["alpha"])
        model.class_doc_counts = Counter(data["class_doc_counts"])
        model.class_feature_counts = defaultdict(Counter, {
            c: Counter(fc) for c, fc in data["class_feature_counts"].items()
        })
        model.class_total_features = Counter(data["class_total_features"])
        model.vocabulary = set(data["vocabulary"])
        model.trained = data["trained"]
        return model


def load_or_train(data_path: Path, model_path: Path = MODEL_PATH) -> NaiveBayesClassifier:
    """Загружает сохранённую модель или обучает с нуля по датасету."""
    if model_path.exists():
        return NaiveBayesClassifier.load(model_path)
    samples = json.loads(data_path.read_text(encoding="utf-8"))
    model = NaiveBayesClassifier()
    model.fit(samples)
    model.save(model_path)
    return model
