"""Tests for the pure-Python Naive Bayes model (no torch required)."""

import numpy as np
import pytest

from model import CLASSES, NaiveBayesClassifier, extract_features


SAMPLE = [
    {"text": "чистый элегантный код с тестами", "label": "норм"},
    {"text": "быстро надежно и просто", "label": "норм"},
    {"text": "легаси монолит на костылях", "label": "хуйня"},
    {"text": "баги сыпятся дедлайн горит", "label": "хуйня"},
    {"text": "ну нормально в принципе", "label": "так себе"},
    {"text": "терпимо но могло быть лучше", "label": "так себе"},
]


def test_features_are_deterministic():
    a = extract_features("Legasi Monolith 2024")
    b = extract_features("Legasi Monolith 2024")
    assert a == b
    assert any(k.startswith("w:") for k in a)
    assert any(k.startswith("c:") for k in a)


def test_fit_predict_and_proba_sums_to_one():
    model = NaiveBayesClassifier()
    model.fit(SAMPLE)
    proba = model.predict_proba("чистый код с тестами")
    assert set(proba) == set(CLASSES)
    assert abs(sum(proba.values()) - 1.0) < 1e-6
    assert model.predict("чистый код с тестами") == "норм"
    assert model.predict("легаси на костылях") == "хуйня"


def test_save_load_roundtrip(tmp_path):
    model = NaiveBayesClassifier()
    model.fit(SAMPLE)
    path = tmp_path / "m.json"
    model.save(path)
    loaded = NaiveBayesClassifier.load(path)
    for text in ["чистый код", "легаси монолит", "ну нормально"]:
        assert loaded.predict_proba(text) == pytest.approx(model.predict_proba(text))


def test_partial_fit_updates_model():
    model = NaiveBayesClassifier()
    model.fit(SAMPLE)
    before = model.predict_proba("микросервисы")
    for _ in range(5):
        model.partial_fit("микросервисы это хуйня", "хуйня")
    after = model.predict_proba("микросервисы")
    assert after["хуйня"] > before["хуйня"]


def test_predict_requires_training():
    model = NaiveBayesClassifier()
    with pytest.raises(RuntimeError):
        model.predict("anything")


def test_invalid_label_rejected():
    model = NaiveBayesClassifier()
    with pytest.raises(ValueError):
        model.partial_fit("text", "неизвестный класс")
