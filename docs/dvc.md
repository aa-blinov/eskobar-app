# DVC / pipeline / model registry

How the training pipeline is orchestrated, where parameters live, and how
model artifacts are registered and published.

## What DVC does here (and what it does not)

- `dvc.yaml` declares the pipeline stage by stage, mirroring `train_all.py`:
  `generate_data.py` -> `eskobar.py --train` (NB) -> `train_bge_head.py` ->
  `eval_browser.py --final` x3 (mpnet / bge-m3 / e5-small) -> `calibrate` stage
  (`calibrate_heads.py` + sync of `browser_head.json`/`.npz` from the
  calibrated default head — merged into one stage so DVC guarantees the order;
  sync must run after calibration or `browser_head.json` keeps a stale
  temperature) -> `scripts/register_model.py` -> `pytest tests/`.
  The MLP heads (`web/head*_mlp.json` via `train_mlp_heads.py`, a parallel
  workstream) are intentionally not declared; `calibrate_heads.py` picks them
  up when present and the registry script catches them via the `web/head*.json`
  glob.
- All pipeline artifacts (`train_data.json`, `model.json`, `bge_head.npz`,
  `web/head*.json`, `browser_head.json`, `models/registry.json`) are plain
  **git-tracked files** (`cache: false` in `dvc.yaml`). DVC orchestrates the
  pipeline and version-locks it in `dvc.lock` — commit `dvc.lock` together
  with `dvc.yaml` and `params.yaml`.
- DVC does **not** replace `train_all.py`: `python train_all.py` remains the
  one-command full retrain. `dvc repro` runs the same stages with dependency
  tracking.
- Large binaries (e.g. a fine-tuned encoder under `models/`) are the case for
  `dvc add` + `dvc push` to the remote (below), not for git.

## Setup (already done in this repo)

- `dvc init` created `.dvc/` (commit `.dvc/config` and `.dvc/.gitignore`;
  `.dvc/tmp`, `.dvc/cache`, `.dvc/config.local` are git-ignored automatically).
- Default remote `localstore` points to `E:/pet/eskobar-dvc-store` — a
  directory **outside the repo** (see `.dvc/config`). It is a machine-local
  absolute path: on another machine override it without editing the committed
  config:

  ```bash
  dvc remote modify --local localstore url /path/to/your/dvc-store
  ```

  (`--local` writes to `.dvc/config.local`, which is git-ignored.)

## params.yaml

`params.yaml` is the canonical parameter list. `dvc.yaml` references values
via `${...}` wherever the underlying script actually accepts them
(`generate.synthetic_count` as argv, `browser.*` as env vars / artifact
paths); DVC tracks such references automatically.

Values the scripts currently **hardcode** (eval split seeds 42/43 and ratios
0.25/0.20, logreg lr/epochs, BGE head lr/epochs) are collected in
`params.yaml` as a reference, each with a comment naming the file that
hardcodes it. Changing a hardcoded value in `params.yaml` alone does **not**
change script behaviour until the script is wired to read `params.yaml`.

WARNING: `calibrate_heads.py` hardcodes the `web/head*.json` paths — if you
change a `browser.*_head` value in `params.yaml`, update `calibrate_heads.py`
to match.

## Commands

```bash
dvc dag        # show the pipeline graph (no execution)
dvc status     # what would re-run and why (no execution)
dvc repro      # run the full pipeline (same scope as python train_all.py)
```

NOTE on `calibrate`: `calibrate_heads.py` rewrites `web/head*.json` in place,
and DVC forbids a file being both a dependency and an output of the same
stage, so the head files stay deps-only (the stage's outs are
`browser_head.json` / `browser_head.npz`, produced by the sync step that
follows calibration inside the same stage). Verified empirically on DVC 3.67:
`dvc repro` stays correct (no silent loss of calibration), but the head
stages + `calibrate` re-run on every invocation — the heads on disk carry the
temperature while `dvc.lock` holds the pre-calibration hashes. Treat
`dvc repro` as a full pipeline run, exactly like `python train_all.py`; do not
expect incrementality around `calibrate`.

## Model registry

```bash
python scripts/register_model.py
```

Scans `models/<subdir>/` (metrics from `metrics.json` when present — works
fine without it and without `models/` at all), `web/head*.json`,
`browser_head.json`, `model.json` and `bge_head.npz`, and writes
`models/registry.json`: for every model — name, kind, artifact path, version
(sha256 of the content, 12 hex chars), date (artifact mtime, UTC) and metrics
(accuracy / temperature where available).

The output is deterministic (dates come from artifact mtimes, not from the
current time), so the script is idempotent: same artifacts -> byte-identical
`registry.json`. Safe to run in CI. Commit `models/registry.json` after
retraining.

## Large artifacts (optional)

For binaries too big for git (e.g. `models/e5-small-ft/` from
`finetune_encoder.py`):

```bash
dvc add models/e5-small-ft     # creates models/e5-small-ft.dvc, git-ignore the dir
dvc push                       # uploads to the `localstore` remote
# on another machine: dvc pull
```

Commit the `.dvc` pointer file, not the directory.

## CI

`.github/workflows/pipeline.yml` is **manual-only** (`workflow_dispatch`).
Training downloads three encoders and retrains everything — too heavy for a
per-push trigger; the fast checks live in `ci.yml`. The workflow installs
`requirements.txt` + `requirements-ml.txt` + `requirements-dev.txt` (CPU
torch), runs `python train_all.py`, runs pytest, refreshes the registry and
uploads `web/` as the `web-build` artifact. It does not deploy anything.

## Publishing to GitHub Pages

The public demo is the static build in `web/`, served from the `gh-pages`
branch (https://aa-blinov.github.io/eskobar-app/). Publishing is a deliberate
manual step — put the **contents** of `web/` at the root of `gh-pages`:

```bash
python train_all.py            # or: dvc repro, or download the web-build artifact
git worktree add ../eskobar-pages gh-pages
rsync -a --delete web/ ../eskobar-pages/
cd ../eskobar-pages
git add -A
git commit -m "Publish web build"
git push origin gh-pages
cd .. && git worktree remove eskobar-pages
```

On Windows without rsync: copy the files with Explorer/`xcopy` instead — the
result must be the contents of `web/` at the branch root.
