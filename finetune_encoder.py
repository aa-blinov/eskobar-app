#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
П.7: fine-tuning энкодера end-to-end (не только головы).

Берём intfloat/multilingual-e5-small (тот же энкодер что browser "tiny"),
вешаем классификационную голову (AutoModelForSequenceClassification, 3 класса)
и дообучаем ВЕСЬ энкодер на train-сплите живого датасета.

Сплит честный и тот же что в eval.py / eval_browser.py: test 25% (seed 42),
val 20% от остатка (seed 43). Метрика TEST сравнивается с frozen-головой
(logreg на тех же эмбеддингах, tiny TEST=68.8%).

Запуск: python finetune_encoder.py [--epochs 3] [--onnx]
  --onnx  дополнительно экспортировать лучшую модель в ONNX (models/e5-small-ft/onnx/)

Результат: models/e5-small-ft/ (save_pretrained) + metrics.json.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).parent
MODEL_NAME = "intfloat/multilingual-e5-small"
PREFIX = "query: "
CLASSES = ["норм", "так себе", "хуйня"]
OUT_DIR = BASE_DIR / "models" / "e5-small-ft"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--onnx", action="store_true")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from eval import stratified_split

    set_seed(42)
    seed_data = json.loads((BASE_DIR / "manual_seed.json").read_text(encoding="utf-8"))
    living = json.loads((BASE_DIR / "living_data.json").read_text(encoding="utf-8"))
    data = seed_data + living
    test, rest = stratified_split(data, 0.25, seed=42)
    val, train = stratified_split(rest, 0.20, seed=43)
    print(f"train={len(train)}, val={len(val)}, test={len(test)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(CLASSES))

    class PairDataset(Dataset):
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            s = self.samples[i]
            enc = tokenizer(PREFIX + s["text"], truncation=True,
                            max_length=48, padding="max_length",
                            return_tensors="pt")
            return {k: v.squeeze(0) for k, v in enc.items()}, \
                CLASSES.index(s["label"])

    def evaluate(samples) -> float:
        model.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(samples), 32):
                batch = samples[i:i + 32]
                enc = tokenizer([PREFIX + s["text"] for s in batch],
                                truncation=True, max_length=48, padding=True,
                                return_tensors="pt")
                logits = model(**enc).logits
                pred = logits.argmax(dim=1).tolist()
                correct += sum(p == CLASSES.index(s["label"])
                               for p, s in zip(pred, batch))
        return correct / len(samples)

    loader = DataLoader(PairDataset(train), batch_size=8, shuffle=True)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01,
                              foreach=False)

    best_val, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for batch, labels in loader:
            optim.zero_grad()
            out = model(**batch, labels=labels)
            out.loss.backward()
            optim.step()
            total_loss += float(out.loss)
        val_acc = evaluate(val)
        print(f"epoch {epoch}: loss={total_loss / len(loader):.4f} "
              f"val={val_acc:.1%} ({time.time() - t0:.0f}s)", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = evaluate(test)
    print(f"\nFine-tuned e5-small: val={best_val:.1%} TEST={test_acc:.1%}", flush=True)
    print("(frozen tiny logreg на этом же сплите: TEST=68.8%)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    metrics = {
        "model": MODEL_NAME,
        "fine_tuned": True,
        "epochs": args.epochs,
        "train": len(train), "val": len(val), "test": len(test),
        "val_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "frozen_logreg_test_accuracy": 0.688,
        "split": {"test_ratio": 0.25, "test_seed": 42, "val_ratio": 0.20, "val_seed": 43},
    }
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {OUT_DIR}", flush=True)

    if args.onnx:
        try:
            import torch.onnx
            onnx_dir = OUT_DIR / "onnx"
            onnx_dir.mkdir(exist_ok=True)
            model.eval()
            dummy = tokenizer(PREFIX + "тестовая строка", return_tensors="pt",
                             truncation=True, max_length=48, padding="max_length")
            torch.onnx.export(
                model, (dummy["input_ids"], dummy["attention_mask"]),
                onnx_dir / "model.onnx",
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                              "attention_mask": {0: "batch", 1: "seq"},
                              "logits": {0: "batch"}},
                opset_version=17)
            print(f"ONNX exported to {onnx_dir / 'model.onnx'}", flush=True)
        except Exception as e:  # best effort; training result уже сохранён
            print(f"ONNX export failed (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
