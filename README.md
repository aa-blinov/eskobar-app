# Escobar Theorem

A machine-learning classifier for no-win choices. When every option is bad,
the correct answer is a third one: **Escobar**. Built as a joke on top of a
real NLP pipeline: multilingual embeddings plus a softmax head, with an
honest evaluation harness.

Live demo (runs fully in your browser, no server): **https://aa-blinov.github.io/eskobar-app/**

## Quick start

### Install

The browser demo needs nothing — open the Pages URL and the model loads
into your browser (~100 MB the first time, cached afterwards).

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

| Backend | Where | Honest test accuracy |
| --- | --- | --- |
| BGE-m3 + logreg | local server (GPU/CPU) | 79.0% |
| Multilingual mpnet + logreg | **in the browser** (ONNX int8, transformers.js) | 69.8% |
| Naive Bayes (word/char n-grams) | anywhere, zero dependencies | 61.7% |

The browser build runs fully client-side: embeddings are computed on the
device, the text never leaves it. The classification head is a 12 KB softmax
regression, verified to match the Python reference to 0.1%.

## Development

```bash
python eval.py            # honest eval of Naive Bayes (train/val/test split)
python eval_bge.py        # BGE-m3 vs NB on the same split
python eval_browser.py    # browser model (MiniLM/mpnet) on the same split
python train_bge_head.py  # retrain the server BGE head after new labels
python generate_data.py 0 # rebuild train_data.json from hand-labeled data
```

Datasets: `manual_seed.json` (87 seed examples) + `living_data.json` (556
hand-labeled examples across the software development lifecycle, with
contrast pairs). 643 examples total, balanced across the three classes.
Add new labels with `python add_living.py batch.json`.

Evaluation methodology: stratified train/validation/test split of the
hand-labeled data only; hyperparameters are tuned on validation; the test
set is opened once. Synthetic data is excluded from test — an early
synthetic holdout showed a fictitious 96.8% and was discarded.

## License

Code: WTFPL. Fonts (Unbounded, Golos Text): SIL Open Font License.
See [LICENSE](LICENSE). The Escobar meme belongs to the internet.
