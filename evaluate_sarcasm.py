#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка реакции классификатора теоремы Эскобара на сарказм.

Прогоняет тексты из sarcasm_eval.json через две модели:
  (а) Naive Bayes — model.NaiveBayesClassifier.load() (model.json), быстро;
  (б) logreg-голова браузерной модели — browser_model.LogregHead + browser_model.embed().

ВАЖНО про голову (б): в репозитории лежат ДВА артефакта головы:
  --head json (по умолчанию): browser_head.json — голова, синхронная с веб-сборкой
      (web/head.json), 768-d под sentence-transformers/paraphrase-multilingual-mpnet-base-v2.
      ESCOBAR_BROWSER_MODEL выставляется из поля "model" этого файла.
  --head npz: browser_head.npz — читается напрямую через np.load (LogregHead.load()
      теперь предпочитает json, см. AGENTS.md). Артефакты синхронизированы
      train_all.py; исторически npz устаревал (384-d от другой модели, ~36%
      на собственных train-текстах) — это и было поймано этим скриптом.
      Оставлен в скрипте для воспроизводимости и честного сравнения.

Для новых текстов эмбеддинги досчитываются на CPU и кэшируются в
data_raw_sarcasm/ (специально НЕ в корневой embeddings_*.npz, чтобы не трогать
файлы других агентов).

Вывод: таблица текст -> класс + вероятности по обеим моделям, сверка с полем
"expected" для русского ручного набора, сводная статистика по группам.
Полные результаты сохраняются в JSON (--json-out).

Использование:
    python evaluate_sarcasm.py                # NB + logreg (json-голова, mpnet)
    python evaluate_sarcasm.py --head npz     # NB + logreg (npz-голова, MiniLM)
    python evaluate_sarcasm.py --skip-logreg  # только NB (секунды)
    python evaluate_sarcasm.py --threads 2    # меньше ядер CPU (кто-то ещё считает)
    python evaluate_sarcasm.py --sanity 0     # без проверки головы на train-текстах
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).parent
EVAL_PATH = BASE_DIR / "sarcasm_eval.json"
SCRATCH_DIR = BASE_DIR / "data_raw_sarcasm"


def pct(proba: dict) -> str:
    return " ".join(f"{c}={proba[c] * 100:.0f}%" for c in proba)


def label_of(proba: dict) -> str:
    return max(proba, key=proba.get)


def run_nb(items: list[dict]) -> None:
    from model import NaiveBayesClassifier
    nb = NaiveBayesClassifier.load()  # model.json
    for it in items:
        proba = nb.predict_proba(it["text"])
        it["nb"] = {"label": label_of(proba), "proba": proba}


def run_logreg(items: list[dict], threads: int, head_kind: str, sanity: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))

    if head_kind == "json":
        # Голова из browser_head.json (синхронна с web/head.json); модель
        # эмбеддера берём из её поля "model" — ДО импорта browser_model,
        # который читает ESCOBAR_BROWSER_MODEL на уровне модуля.
        head_doc = json.loads((BASE_DIR / "browser_head.json").read_text(encoding="utf-8"))
        os.environ["ESCOBAR_BROWSER_MODEL"] = head_doc["model"]
    else:
        # npz-режим: веса читаем из browser_head.npz НАПРЯМУЮ (LogregHead.load()
        # с недавнего времени предпочитает json — см. AGENTS.md). Эмбеддер
        # берём тот же что у json-головы: артефакты синхронизированы train_all.py.
        head_doc = json.loads((BASE_DIR / "browser_head.json").read_text(encoding="utf-8"))
        os.environ["ESCOBAR_BROWSER_MODEL"] = head_doc["model"]

    import numpy as np
    import torch
    torch.set_num_threads(threads)

    import browser_model
    # Кэш эмбеддингов уводим в data_raw_sarcasm/, чтобы не создавать/не менять
    # корневые embeddings_*.npz (их трогают параллельные задачи).
    SCRATCH_DIR.mkdir(exist_ok=True)
    tag = browser_model.MODEL_NAME.replace("/", "_").replace("-", "_")
    browser_model.CACHE_PATH = SCRATCH_DIR / f"embeddings_sarcasm_{tag}.npz"

    if head_kind == "json":
        head = browser_model.LogregHead()
        head.W = np.array(head_doc["W"], dtype=np.float32)
        head.b = np.array(head_doc["b"], dtype=np.float32)
        head.T = float(head_doc.get("temperature") or 1.0)
        head_src = f"browser_head.json (model={head_doc['model']})"
    else:
        data = np.load(BASE_DIR / "browser_head.npz")
        head = browser_model.LogregHead()
        head.W = data["W"]
        head.b = data["b"]
        head.T = float(data["T"]) if "T" in data.files else 1.0
        head_src = "browser_head.npz (direct np.load)"
    dim = head.W.shape[0]
    print(f"[logreg] head: {head_src}, W={tuple(head.W.shape)}, "
          f"encoder={browser_model.MODEL_NAME} (dim {dim})", flush=True)

    # Sanity: голова должна воспроизводить разметку на обучающих текстах.
    # Если нет — голова устарела/не согласована с эмбеддером, и eval бессмысленен.
    if sanity > 0:
        train = browser_model.load_living()
        sample = train[:sanity]
        Xs = browser_model.embed([s["text"] for s in sample])
        ok = 0
        for s, x in zip(sample, Xs):
            p = head.predict_proba(x)
            ok += int(browser_model.CLASSES[int(np.argmax(p))] == s["label"])
        acc = ok / len(sample)
        flag = "OK" if acc >= 0.6 else "ВНИМАНИЕ: голова не воспроизводит train"
        print(f"[logreg] sanity на {len(sample)} train-текстах: "
              f"{ok}/{len(sample)} = {acc:.3f} — {flag}", flush=True)

    texts = [it["text"] for it in items]
    print(f"[logreg] embedding {len(texts)} texts on CPU "
          f"(threads={threads}), cache -> {browser_model.CACHE_PATH.name} ...",
          flush=True)
    X = browser_model.embed(texts)
    if X.shape[1] != dim:
        raise RuntimeError(
            f"Размерность эмбеддингов {X.shape[1]} != размерность головы {dim}. "
            f"Голова browser_head.npz обучена на другой модели, чем "
            f"ESCOBAR_BROWSER_MODEL={browser_model.MODEL_NAME!r}. "
            f"Выставь ESCOBAR_BROWSER_MODEL под голову или обнови голову."
        )
    classes = browser_model.CLASSES
    for it, x in zip(items, X):
        p = head.predict_proba(x)
        proba = {c: float(p[i]) for i, c in enumerate(classes)}
        it["logreg"] = {"label": label_of(proba), "proba": proba}


def summarize(items: list[dict], model_key: str) -> dict:
    """Сводная статистика по группам для одной модели."""
    out = {}
    groups = sorted({it["group"] for it in items})
    for g in groups:
        sub = [it for it in items if it["group"] == g and model_key in it]
        if not sub:
            continue
        labels = Counter(it[model_key]["label"] for it in sub)
        entry = {
            "n": len(sub),
            "label_counts": dict(labels),
            "mean_proba": {
                c: round(sum(it[model_key]["proba"][c] for it in sub) / len(sub), 4)
                for c in sub[0][model_key]["proba"]
            },
        }
        with_expected = [it for it in sub if "expected" in it]
        if with_expected:
            correct = sum(1 for it in with_expected
                          if it[model_key]["label"] == it["expected"])
            entry["expected_match"] = f"{correct}/{len(with_expected)}"
            entry["accuracy"] = round(correct / len(with_expected), 4)
            per_class = {}
            for it in with_expected:
                exp = it["expected"]
                per_class.setdefault(exp, [0, 0])
                per_class[exp][1] += 1
                if it[model_key]["label"] == exp:
                    per_class[exp][0] += 1
            entry["per_expected_class"] = {
                k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())
            }
        out[g] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-logreg", action="store_true",
                    help="только Naive Bayes (быстро, без эмбеддера)")
    ap.add_argument("--head", choices=["json", "npz"], default="json",
                    help="артефакт logreg-головы: json = browser_head.json (синхронна с "
                         "веб-сборкой, по умолчанию), npz = browser_head.npz "
                         "(LogregHead.load(); на момент написания устарел)")
    ap.add_argument("--sanity", type=int, default=40,
                    help="проверить голову на N train-текстах перед eval (0 = отключить)")
    ap.add_argument("--threads", type=int, default=4,
                    help="потоков CPU для эмбеддера (default: 4)")
    ap.add_argument("--json-out", default=None,
                    help="куда сохранить полные результаты в JSON "
                         "(default: data_raw_sarcasm/sarcasm_results[_<head>].json)")
    ap.add_argument("--top", type=int, default=0,
                    help="показать только первые N текстов таблицы (0 = все)")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    doc = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    items = doc["items"]
    print(f"Загружено {len(items)} текстов из {EVAL_PATH.name}")
    print(f"Источник: {doc['source']['name']} — {doc['source']['repo']}")
    print()

    run_nb(items)
    print("[nb] готово (model.json)")
    if not args.skip_logreg:
        run_logreg(items, args.threads, args.head, args.sanity)
        print("[logreg] готово")
    print()

    # ---------- таблица ----------
    show = items if args.top <= 0 else items[: args.top]
    header = f"{'id':<12} {'text':<52} {'NB':<28} {'logreg':<28} expected"
    print(header)
    print("-" * len(header))
    for it in show:
        text = it["text"]
        if len(text) > 50:
            text = text[:47] + "..."
        nb = it.get("nb", {})
        lr = it.get("logreg", {})
        nb_s = f"{nb.get('label', '-'):<10} {pct(nb.get('proba', {}))}" if nb else "-"
        lr_s = f"{lr.get('label', '-'):<10} {pct(lr.get('proba', {}))}" if lr else "-"
        exp = it.get("expected", "")
        mark = ""
        if exp and nb:
            mark += " NB:{}".format("OK" if nb["label"] == exp else "X")
        if exp and lr:
            mark += " LR:{}".format("OK" if lr["label"] == exp else "X")
        print(f"{it['id']:<12} {text:<52} {nb_s:<28} {lr_s:<28} {exp}{mark}")
    print()

    # ---------- сводка ----------
    models = ["nb"] + ([] if args.skip_logreg else ["logreg"])
    summary = {m: summarize(items, m) for m in models}
    for m in models:
        print(f"=== Сводка: {m} ===")
        for g, s in summary[m].items():
            line = (f"  {g:<24} n={s['n']:<4} labels={s['label_counts']} "
                    f"mean_proba={s['mean_proba']}")
            if "accuracy" in s:
                line += f"\n    expected match: {s['expected_match']} " \
                        f"(acc={s['accuracy']}), per class: {s['per_expected_class']}"
            print(line)
        print()

    # ключевая метрика сарказма: доля саркастических текстов, принятых за "норм"
    print("=== Сарказм принят буквально (pred='норм') ===")
    for m in models:
        for g in ("en_headlines_sarcastic", "en_headlines_normal",
                  "ru_manual_sarcasm", "ru_manual_control"):
            sub = [it for it in items if it["group"] == g and m in it]
            if not sub:
                continue
            literal = sum(1 for it in sub if it[m]["label"] == "норм")
            print(f"  {m:<7} {g:<24} {literal}/{len(sub)} "
                  f"({literal / len(sub) * 100:.0f}%) предсказано 'норм'")
    print()

    if args.json_out:
        out_path = Path(args.json_out)
    else:
        suffix = "" if args.skip_logreg else f"_{args.head}"
        out_path = SCRATCH_DIR / f"sarcasm_results{suffix}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({
        "source": doc["source"],
        "config": {"head": None if args.skip_logreg else args.head,
                   "nb_model": "model.json"},
        "summary": summary,
        "items": items,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Полные результаты: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
