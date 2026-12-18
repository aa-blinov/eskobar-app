# Escobar Theorem

A machine-learning classifier for no-win choices. When every option is bad,
the correct answer is a third one: **Escobar**. Built as a joke on top of a
real NLP pipeline: multilingual embeddings plus a softmax head, with an
honest evaluation harness.

**Live demo (runs fully in your browser, no server): https://aa-blinov.github.io/eskobar-app/**

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/aa-blinov/eskobar-app/actions/workflows/ci.yml/badge.svg)](https://github.com/aa-blinov/eskobar-app/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-GitHub_Pages-yellow)](https://aa-blinov.github.io/eskobar-app/)

![Browser build classifying two bad options](docs/screenshots/browser-demo.png)

## Quick start

### Install

The browser demo needs nothing — open the Pages URL and the model loads
into your browser (~118 MB tiny / ~280 MB lite / ~570 MB full, the first
time only, cached afterwards). Add `?demo=1` to any demo URL to auto-run
the sample classification.

For the local server and CLI, Python 3.11+ is required:

```bash
git clone https://github.com/aa-blinov/eskobar-app.git
cd eskobar-app
python server.py          # web UI on http://127.0.0.1:8777
python eskobar.py "option A" "option B"
```

Optional, for the large server-side model (best quality):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install sentence-transformers
```

## What it does

You pass two or more options. The classifier scores each on three classes
(`fine` / `meh` / `crap`, labelled in Russian in the UI) and returns a verdict:

- all options are crap → the Escobar theorem applies, add a third option;
- at least one is fine → picks the least crap;
- otherwise → recommends adding an "ESCOBAR" option.

Three inference backends, selectable at runtime:

| Backend | Where | Download | Honest test accuracy |
| --- | --- | --- | --- |
| BGE-m3 + logreg | local server (CPU/GPU) | 1.4 GB | 81.5% |
| BGE-m3 + logreg | **in the browser** (ONNX int8) | ~570 MB | 80.3% |
| BGE-m3 + MLP | **in the browser** (ONNX int8) | ~570 MB | 81.5% |
| Multilingual mpnet + logreg | **in the browser** (ONNX int8) | ~280 MB | 72.3% |
| Multilingual mpnet + MLP | **in the browser** (ONNX int8) | ~280 MB | 72.8% |
| Multilingual e5-small + logreg | **in the browser** (ONNX int8) | ~118 MB | 68.8% |
| Multilingual e5-small + MLP | **in the browser** (ONNX int8) | ~118 MB | 68.2% |
| Naive Bayes (word/char n-grams) | anywhere, zero dependencies | — | 63.0% |

The browser build runs fully client-side: embeddings are computed on the
device, the text never leaves it. The classification head is a small softmax
regression or a one-hidden-layer MLP (selectable in the UI); both are
temperature-calibrated on a held-out split. JS inference was verified to
match the Python reference (fp32: to 0.1%, int8 ONNX: within ~1–2 percentage
points).

Fine-tuning the whole e5-small encoder end-to-end (`finetune_encoder.py`)
reaches **72.3%** honest test accuracy vs 68.8% for the frozen logreg head
on the same split — see `docs/finetune.md`. The fine-tuned weights are a
Python-side artifact for now (browser integration needs a
transformers.js-format export).

| Browser build, initial state | Server build with results |
| --- | --- |
| ![Browser initial](docs/screenshots/browser-initial.png) | ![Server UI](docs/screenshots/server-ui.png) |

| Dark theme (follows the OS) | Phone layout (390 px) |
| --- | --- |
| ![Dark theme](docs/screenshots/browser-demo-dark.png) | ![Phone layout](docs/screenshots/browser-demo-phone.png) |

The interface is localized: Russian and English, auto-detected from the
browser language, with a manual switch.

![Browser build, English](docs/screenshots/browser-demo-en.png)

## Development

```bash
python eval.py            # honest eval of Naive Bayes (train/val/test split)
python eval_bge.py        # BGE-m3 vs NB on the same split
python eval_browser.py    # browser model on the same split (ESCOBAR_BROWSER_MODEL)
python train_bge_head.py  # retrain the server BGE head after new labels
python eval_browser.py --final  # retrain the browser head, writes web/head*.json
python train_mlp_heads.py # MLP heads for all three browser models (web/head*_mlp.json)
python calibrate_heads.py # temperature scaling for all six heads
python finetune_encoder.py --epochs 20 --onnx  # end-to-end encoder fine-tune (models/e5-small-ft/)
python train_all.py       # everything above in one command
python evaluate_dataset.py      # dataset quality: duplicates, label noise, leakage, diversity
python generate_data.py 0 # rebuild train_data.json from hand-labeled data
```

Datasets: `manual_seed.json` (85 seed examples) + `living_data.json` (606
hand-labeled examples across the software development lifecycle, with
contrast pairs). 691 examples total, balanced across the three classes.
Add new labels with `python add_living.py batch.json`. Dataset quality is
checked by `python evaluate_dataset.py` (report: docs/dataset-report.md):
zero accidental label noise, zero same-label train/test leakage.

Evaluation methodology: stratified train/validation/test split of the
hand-labeled data only; hyperparameters are tuned on validation; the test
set is opened once. Synthetic data is excluded from test — an early
synthetic holdout showed a fictitious 96.8% and was discarded.

## Architecture

See [docs/architecture.md](docs/architecture.md). Short version: one labeled
dataset, three embedding backends, one softmax head per backend, one verdict
logic. The server hot-reloads models by file mtime; the public surface is
the static Pages build in `web/` (deployed from the `gh-pages` branch).

Agent context and traps: [AGENTS.md](AGENTS.md). Product truth:
[PRODUCT.md](PRODUCT.md). Visual system: [DESIGN.md](DESIGN.md).

## License

Code: MIT © Alexander Blinov — see [LICENSE](LICENSE).
Fonts (Unbounded, Golos Text): SIL Open Font License.
The Escobar meme belongs to the internet.
