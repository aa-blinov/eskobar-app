# Fine-tuning the encoder (end-to-end)

`finetune_encoder.py` fine-tunes the **whole** `intfloat/multilingual-e5-small`
encoder (the browser "tiny" backend) with a 3-class classification head, instead
of training only a head on frozen embeddings.

## Setup

- Same honest split as every other eval in this repo: test 25% (seed 42),
  val 20% of the remainder (seed 43), train = the rest (415 examples).
- `AutoModelForSequenceClassification`, AdamW lr 2e-5, batch 8, max length 48,
  up to 20 epochs; the epoch with the best **validation** accuracy is kept
  (late epochs overfit: train loss 0.014 while val drops back to 67%).
- Input texts keep the `query: ` prefix, matching browser inference.

## Result (honest test split, 173 hand-labeled examples)

| Model | val | TEST |
| --- | --- | --- |
| e5-small frozen + logreg head (browser "tiny") | 70.9% | 68.8% |
| **e5-small fine-tuned end-to-end** | **73.8%** | **72.3%** |

Fine-tuning the encoder beats the frozen logreg head by **+3.5 p.p.** on the
same test split. Metrics are stored in `models/e5-small-ft/metrics.json`.

## Artifacts

- `models/e5-small-ft/` — `save_pretrained` output + `metrics.json`.
  Weights (`model.safetensors`, ~470 MB), the tokenizer and the ONNX export
  are **gitignored** (see .gitignore); rebuild with:

  ```bash
  python finetune_encoder.py --epochs 20 --onnx
  ```

- `models/e5-small-ft/onnx/model.onnx` (+ `model.onnx.data`) — raw
  `BertForSequenceClassification` graph (`input_ids`, `attention_mask` →
  `logits`), opset 18.

## Limitations (honest)

- The ONNX export is a **raw PyTorch graph**, not a transformers.js package:
  loading it in the browser needs onnxruntime-web plus manual tokenization,
  or an optimum-based re-export into the transformers.js format. Browser
  integration of the fine-tuned encoder is **future work**; today the
  fine-tuned model is a Python-side artifact with verified metrics.
- +3.5 p.p. comes from 415 training examples; expect diminishing returns
  and possible overfitting as the dataset grows — re-run the honest split
  eval after adding labels.
- One run crashed with a CPU OOM on a memory-pressured machine; batch 8 +
  `foreach=False` keeps the footprint small. If you hit OOM, close other
  memory hogs and re-run.
