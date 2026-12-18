"""Tests for the dataset-quality heuristics (no embeddings required)."""

import numpy as np

from evaluate_dataset import (
    greedy_clusters,
    is_intended_contrast,
    script_anomalies,
    silhouette_score,
)


def test_intended_contrast_weekdays():
    assert is_intended_contrast("миграция базы в среду ночью", "миграция базы в пятницу ночью")
    assert is_intended_contrast("инцидент закрыли за час", "инцидент закрыли за день")


def test_intended_contrast_rejects_unrelated_pairs():
    assert not is_intended_contrast("чистый код", "легаси монолит")
    assert not is_intended_contrast("деплой в среду", "совсем другой текст про базы")


def test_script_anomalies():
    assert script_anomalies("чистый код с тестами") == []
    assert script_anomalies("clean code 123") == []
    flags = script_anomalies("код 单元 тест")
    assert flags, "CJK characters must be flagged"


def test_silhouette_separable_vs_overlapping():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.05, (30, 2)) + np.array([1.0, 0.0])
    b = rng.normal(0, 0.05, (30, 2)) + np.array([-1.0, 0.0])
    X = np.vstack([a, b]).astype(np.float32)
    y = np.array([0] * 30 + [1] * 30)
    assert silhouette_score(X, y) > 0.5
    # Identical points for both classes -> no separation.
    X2 = np.vstack([a, a]).astype(np.float32)
    assert silhouette_score(X2, y) < 0.2


def test_greedy_clusters_groups_similar_rows():
    sim = np.eye(4)
    sim[0, 1] = sim[1, 0] = 0.95
    sim[2, 3] = sim[3, 2] = 0.95
    assignment = greedy_clusters(sim, 0.8)
    assert assignment[0] == assignment[1]
    assert assignment[2] == assignment[3]
    assert assignment[0] != assignment[2]
