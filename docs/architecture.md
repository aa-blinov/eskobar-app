# Architecture

Three inference backends share one verdict logic and one labeled dataset.

## Data

`manual_seed.json` (85) + `living_data.json` (606) = 691 hand-labeled
examples, three classes, balanced. `generate_data.py` can add synthetic
examples for experiments, but synthetic data is excluded from every test
set — it previously produced a fictitious 96.8% holdout score.

## Backends

1. **Naive Bayes** (`model.py`): word unigrams/bigrams + char trigrams,
   Laplace smoothing, pure Python. Test 63.0%. Fallback everywhere.
2. **Server BGE** (`bge_model.py`): `deepvk/USER-bge-m3` frozen embeddings
   (1024-d) + numpy softmax head. Test 81.5%. Requires torch +
   sentence-transformers; the server picks it automatically when available.
3. **Browser** (`browser_model.py` + `web/`): `paraphrase-multilingual-mpnet-base-v2`
   embeddings (768-d) + the same softmax head. Test 80.3% for bge-m3, 72.3% for mpnet, 68.8% for e5-small. Exported to the
   browser as a pre-quantized ONNX model (`Xenova/...-mpnet-base-v2`,
   int8) loaded by transformers.js; the head runs as a JS matmul + softmax
   from `web/head.json`. Verified: JS probabilities match Python to 0.1%.

## Evaluation

`eval.py`, `eval_bge.py`, `eval_browser.py` share one stratified split
(seeds 42/43): 25% test, 20% of the rest validation, remainder train.
Hyperparameters are chosen on validation; test is opened once. This keeps
the reported numbers honest as the dataset grows.

## Serving

`server.py` (stdlib) serves the Russian UI, a JSON API, and static files.
It hot-reloads models by file mtime, so CLI retraining never requires a
restart. The public surface is the GitHub Pages build in `web/` — fully
client-side, no server involved.
