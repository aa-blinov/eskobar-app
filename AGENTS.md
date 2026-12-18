# AGENTS.md — agent context for `eskobar-app`

ML classifier for the Escobar meme ("both options suck → add a third").
Browser-first demo plus a local Python server/CLI. Russian UI, English docs.

## Run / build / test

```bash
python server.py            # local web UI + API on http://127.0.0.1:8777
python -m http.server 8778 --directory web   # browser build (client-side ML)
python eskobar.py "A" "B"   # CLI (Naive Bayes by default, --bge for BGE-m3)
python eval.py              # honest eval: Naive Bayes
python eval_bge.py          # honest eval: BGE-m3 vs NB, same split
python eval_browser.py      # honest eval: browser model (set ESCOBAR_BROWSER_MODEL)
python train_bge_head.py    # retrain server BGE head after new labels
python eval_browser.py --final   # retrain browser head, writes web/head.json
```

No build step. No unit test framework yet — evaluation scripts are the tests.

## Where things live

| Path | What it is |
| --- | --- |
| `eskobar.py` | CLI + verdicts |
| `model.py` | Naive Bayes (pure Python) |
| `bge_model.py` | Server BGE-m3 embeddings + logreg head |
| `browser_model.py` | Browser model embeddings + logreg head (env `ESCOBAR_BROWSER_MODEL`) |
| `server.py` | stdlib HTTP server, JSON API, static files, hot-reload by mtime |
| `index.html` | Server UI (neobrutalism, Russian) |
| `web/` | Browser build: client-side ONNX inference, RU/EN i18n |
| `web/head.json` | Browser logreg head weights (regenerate, do not hand-edit) |
| `manual_seed.json`, `living_data.json` | Hand-labeled data (643 total) |
| `eval*.py` | Honest evaluation harnesses |
| `assets/fonts/` | Self-hosted Unbounded + Golos Text |
| `docs/` | Guides and architecture |

## Traps

- **Never evaluate on synthetic holdout.** It showed a fictitious 96.8%.
  Test sets come from hand-labeled data only; seeds 42/43 fix the split.
- **Embedding caches are model-specific.** `embeddings_*.npz` keyed by model
  name; switching `ESCOBAR_BROWSER_MODEL` without its own cache mixes vectors.
- **`web/head.json` and `browser_head.json` must stay in sync** — copy after
  every `eval_browser.py --final`.
- **`browser_head.npz` can go stale silently.** It once held a 384-d head
  from a different model (no temperature) while the json was re-synced;
  `LogregHead.load()` served the stale head. Fixed: load() prefers the json,
  train_all.py rebuilds the npz from it AFTER calibrate_heads.py, and
  tests/test_heads.py::test_browser_head_artifacts_stay_in_sync guards it.
- **`bge_model` imports torch lazily** (inside `get_encoder()`), so
  `from bge_model import BgeClassifier` succeeds even without torch.
  `server.get_model()` must probe `sentence_transformers` before picking
  the BGE path — otherwise the server 500s on the first predict in
  torch-less environments (this is what turned CI red). `ESCOBAR_FORCE_NB=1`
  forces the NB fallback (used by tests).
- **Server hot-reload watches mtime** of `model.json` / `bge_head.npz`;
  CLI `--teach` while the server runs is safe because of this.
- **Browser model quality is lower** (69.8% vs 79.0% server). Do not claim
  parity in docs.
- **transformers.js v4 ignores `quantized: true`** — use `dtype: 'q8'`
  (maps to `model_quantized.onnx`). With the old flag it silently downloads
  the fp32 model (1.1 GB for mpnet instead of 278 MB).
- **int8 vs fp32 embeddings shift probabilities by ~1–2 pp**: the head is
  trained on Python fp32 embeddings, the browser runs int8 ONNX. Classes are
  stable on probes; exact percentages differ slightly. Verified in Node
  (`/tmp/webtest/test*.mjs`).
- **bge-m3 uses CLS pooling**, mpnet uses mean — see `MODELS` in `web/index.html`.
- **Model download progress is aggregated across .onnx files** in
  `progress_callback`; per-file progress made the bar jump between config,
  tokenizer and model.
- **Git Bash paths vs Windows Python**: `/tmp` and `/c/...` fail in
  `python -c` and Node; use absolute Windows paths inside code.
- The server is **not production-hardened** (no auth, no rate limit). Do not
  deploy it publicly as-is; the Pages build is the public surface.
