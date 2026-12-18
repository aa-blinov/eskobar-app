#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка качества ДАТАСЕТА (не модели). Подходы: data-centric AI practices —
exact/near-duplicate detection (cosine >= 0.95), label-noise flagging,
diversity coverage, class separability, train/test leakage.

Использует эмбеддинги BAAI/bge-m3 (кэш embeddings_BAAI_bge_m3.npz).
Отчёт: консоль + docs/dataset-report.md.

Запуск: python evaluate_dataset.py
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from browser_model import embed
from eval import stratified_split
from model import CLASSES

BASE_DIR = Path(__file__).parent
NEAR_DUP_THRESHOLD = 0.95   # практики: 0.92–0.95
CLUSTER_THRESHOLD = 0.80    # семантические кластеры для diversity
LEAK_THRESHOLD = 0.90       # мягче: утечка даже на похожих формулировках

# Токены, по которым датасет намеренно строит контрастные пары
# (одинаковая ситуация, разный исход -> разная метка). Это НЕ label noise.
CONTRAST_TOKENS = {
    "пятницу", "пятница", "среду", "среда", "вторник", "четверг", "понедельник",
    "утром", "вечером", "ночью", "днём", "днем",
    "час", "часа", "день", "дня", "неделю", "недели", "минуту", "минуты",
}


def is_intended_contrast(t1: str, t2: str) -> bool:
    """Пара различается только контрастными токенами (дни недели, время суток)."""
    w1 = set(re.findall(r"[a-zа-яё]+", t1.lower()))
    w2 = set(re.findall(r"[a-zа-яё]+", t2.lower()))
    diff = (w1 ^ w2)
    return bool(diff) and diff <= CONTRAST_TOKENS


def load_data():
    seed = json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
    living = json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    return seed + living


def script_anomalies(text: str) -> list[str]:
    """Находит подозрительные символы: не-кириллическая/не-латинская письменность."""
    flags = []
    for ch in text:
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            flags.append(f"unnamed char {ch!r}")
            continue
        if "CYRILLIC" not in name and "LATIN" not in name:
            flags.append(f"{ch!r} ({name})")
    return sorted(set(flags))


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette по cosine distance, numpy, O(n^2)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-12)
    sim = Xn @ Xn.T
    dist = 1 - sim
    n = len(X)
    scores = []
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        a = dist[i][same].mean() if same.any() else 0.0
        b = min(dist[i][labels == c].mean() for c in set(labels) if c != labels[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def greedy_clusters(sim: np.ndarray, threshold: float) -> np.ndarray:
    """Жадная кластеризация: новая точка joins кластер если sim к центроиду >= threshold."""
    n = len(sim)
    assignment = np.full(n, -1)
    centroids = []
    for i in range(n):
        best, best_sim = -1, -1.0
        for ci, members in enumerate(centroids):
            s = sim[i][members].mean()
            if s > best_sim:
                best, best_sim = ci, s
        if best >= 0 and best_sim >= threshold:
            assignment[i] = best
            centroids[best].append(i)
        else:
            assignment[i] = len(centroids)
            centroids.append([i])
    return assignment


def main() -> None:
    data = load_data()
    texts = [d["text"] for d in data]
    labels = np.array([CLASSES.index(d["label"]) for d in data])
    n = len(data)
    print(f"Dataset: {n} examples\n")

    report = []
    def out(line=""):
        print(line)
        report.append(line)

    # --- 1. Базовая статистика ---
    out("## 1. Basic statistics")
    dist = Counter(d["label"] for d in data)
    out(f"- Class balance: {dict(dist)}")
    lengths = [len(t) for t in texts]
    out(f"- Length (chars): min={min(lengths)}, median={sorted(lengths)[n//2]}, max={max(lengths)}")
    words = [len(t.split()) for t in texts]
    out(f"- Length (words): min={min(words)}, median={sorted(words)[n//2]}, max={max(words)}")
    out()

    # --- 2. Точные дубликаты ---
    out("## 2. Exact duplicates")
    seen = Counter(t.lower().strip() for t in texts)
    dups = {t: c for t, c in seen.items() if c > 1}
    out(f"- Exact duplicate texts: {len(dups)}")
    for t, c in list(dups.items())[:5]:
        out(f"  {c}x {t[:70]}")
    out()

    # --- 3. Аномалии письменности ---
    out("## 3. Script anomalies (non-Cyrillic/Latin characters)")
    anomalies = [(t, script_anomalies(t)) for t in texts]
    anomalies = [(t, f) for t, f in anomalies if f]
    out(f"- Texts with suspicious characters: {len(anomalies)}")
    for t, f in anomalies[:10]:
        out(f"  {f} :: {t[:60]}")
    short = [t for t in texts if len(t.strip()) < 10]
    out(f"- Very short texts (<10 chars): {len(short)} {short[:5]}")
    out()

    # --- Эмбеддинги для семантических проверок ---
    print("Computing/loading BGE-m3 embeddings...")
    X = embed(texts)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -1)

    # --- 4. Near-duplicates ---
    out("## 4. Near-duplicates (cosine >= %.2f)" % NEAR_DUP_THRESHOLD)
    pairs = [(i, j, sim[i, j]) for i in range(n) for j in range(i + 1, n)
             if sim[i, j] >= NEAR_DUP_THRESHOLD]
    out(f"- Near-duplicate pairs: {len(pairs)}")
    for i, j, s in sorted(pairs, key=lambda p: -p[2])[:10]:
        out(f"  {s:.3f} | {texts[i][:45]!r} <-> {texts[j][:45]!r}")
    out()

    # --- 5. Label consistency (label noise) ---
    out("## 5. Label consistency: similar pairs with DIFFERENT labels")
    noisy = [(i, j, sim[i, j]) for i, j, s in pairs if labels[i] != labels[j]]
    noisy += [(i, j, sim[i, j]) for i in range(n) for j in range(i + 1, n)
              if 0.90 <= sim[i, j] < NEAR_DUP_THRESHOLD and labels[i] != labels[j]]
    intended = [(i, j, s) for i, j, s in noisy if is_intended_contrast(texts[i], texts[j])]
    accidental = [(i, j, s) for i, j, s in noisy if not is_intended_contrast(texts[i], texts[j])]
    out(f"- Conflicting-label similar pairs: {len(noisy)} "
        f"(intended contrast: {len(intended)}, accidental label noise: {len(accidental)})")
    for i, j, s in sorted(intended, key=lambda p: -p[2])[:5]:
        out(f"  [contrast] {s:.3f} | [{data[i]['label']}] {texts[i][:40]!r} <-> [{data[j]['label']}] {texts[j][:40]!r}")
    for i, j, s in sorted(accidental, key=lambda p: -p[2])[:15]:
        out(f"  [NOISE?] {s:.3f} | [{data[i]['label']}] {texts[i][:40]!r} <-> [{data[j]['label']}] {texts[j][:40]!r}")
    out()

    # --- 6. Train/test leakage ---
    out("## 6. Train/test leakage (near-duplicates across the eval split)")
    test_idx, rest_idx = stratified_split(data, 0.25, seed=42)
    test_set = {id(x) for x in test_idx}
    is_test = np.array([id(d) in test_set for d in data])
    leaks = [(i, j, sim[i, j]) for i in range(n) for j in range(i + 1, n)
             if sim[i, j] >= LEAK_THRESHOLD and is_test[i] != is_test[j]]
    leak_same = [(i, j, s) for i, j, s in leaks if labels[i] == labels[j]]
    leak_contrast = [(i, j, s) for i, j, s in leaks if labels[i] != labels[j]]
    out(f"- Cross-split similar pairs (>= {LEAK_THRESHOLD}): {len(leaks)} "
        f"(same-label leakage: {len(leak_same)}, contrast pairs: {len(leak_contrast)})")
    out(f"- Test size: {int(is_test.sum())} of {n}")
    for i, j, s in sorted(leak_same, key=lambda p: -p[2])[:8]:
        out(f"  [LEAK] {s:.3f} | {texts[i][:40]!r} <-> {texts[j][:40]!r} (same label — may inflate metrics)")
    for i, j, s in sorted(leak_contrast, key=lambda p: -p[2])[:5]:
        out(f"  [contrast] {s:.3f} | {texts[i][:40]!r} <-> {texts[j][:40]!r} (test checks the distinction — useful)")
    out()

    # --- 7. Diversity ---
    out("## 7. Diversity")
    all_words = [w for t in texts for w in re.findall(r"[a-zа-яё]+", t.lower())]
    vocab = set(all_words)
    out(f"- Vocabulary: {len(vocab)} unique words / {len(all_words)} total (TTR={len(vocab)/len(all_words):.3f})")
    bigrams = set()
    for t in texts:
        ws = re.findall(r"[a-zа-яё]+", t.lower())
        bigrams.update(zip(ws, ws[1:]))
    out(f"- Distinct word bigrams: {len(bigrams)}")
    clusters = greedy_clusters(sim, CLUSTER_THRESHOLD)
    sizes = Counter(clusters)
    out(f"- Semantic clusters (sim >= {CLUSTER_THRESHOLD}): {len(sizes)}")
    out(f"- Largest clusters: {sizes.most_common(5)}")
    per_class_clusters = {}
    for c in range(len(CLASSES)):
        idx = np.where(labels == c)[0]
        sub = sim[np.ix_(idx, idx)]
        per_class_clusters[CLASSES[c]] = len(set(greedy_clusters(sub, CLUSTER_THRESHOLD)))
    out(f"- Clusters per class: {per_class_clusters}")
    out()

    # --- 8. Class separability ---
    out("## 8. Class separability (silhouette on embeddings, -1..1)")
    sil = silhouette_score(X, labels)
    out(f"- Silhouette score: {sil:.3f}")
    out("  (>0.3 — классы хорошо разделимы; ~0 — перекрываются; <0 — разметка противоречит семантике)")
    out()

    # --- 9. Recommendations ---
    out("## 9. Summary & recommendations")
    out(f"- Accidental label noise candidates: {len(accidental)} — review and relabel if any.")
    out(f"- Same-label cross-split pairs: {len(leak_same)} of {n} examples "
        f"({len(leak_same)/n:.1%}) — deduplicate before final eval if >1%.")
    out(f"- Silhouette {sil:.3f}: classes overlap semantically; expected for a blurry")
    out("  fine/meh boundary. The linear head still separates them (see eval_*.py).")
    out(f"- Diversity: {len(sizes)} semantic clusters for {n} examples — "
        + ("healthy." if len(sizes) / n > 0.7 else "consider adding varied phrasings."))
    out()

    (BASE_DIR / "docs" / "dataset-report.md").write_text(
        "# Dataset quality report\n\nGenerated by `python evaluate_dataset.py`.\n\n"
        + "\n".join(report) + "\n", encoding="utf-8")
    print("\nReport written to docs/dataset-report.md")


if __name__ == "__main__":
    main()
