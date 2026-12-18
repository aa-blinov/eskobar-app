# Changelog

All notable changes to eskobar-app. Versions are ordered newest first.

<!--
  The format is Keep a Changelog. Each entry says what changed and why it
  was worth changing.

  The traps do not go here. They go in AGENTS.md, because the changelog is
  read by the people who use the software and the traps are read by whoever
  works on the code next.
-->

## [Unreleased]

### Added

- Test suite: 23 pytest tests covering the NB model, all classification
  heads (including int8 quantization and temperature-scaling regressions),
  dataset quality (label noise, leakage), and the HTTP server routing.
- `requirements.txt` (runtime), `requirements-ml.txt` (training),
  `requirements-dev.txt` (tests) with pinned versions.
- `train_all.py`: one command rebuilds everything — dataset, NB model,
  server head, three browser heads, calibration, then runs the tests.
- `calibrate_heads.py`: temperature scaling fitted on a held-out split;
  per-head temperatures are stored in `web/head*.json` and applied both in
  `browser_model.py` and in the browser (`web/index.html`).
- `Dockerfile` + `.dockerignore`: the server runs in a container
  (`docker build` verified; image ~285 MB).
- Web app: dark/light theme toggle (persisted in localStorage), shareable
  `?options=` links, result export to JSON, classification history
  (last 10, persisted, click to re-run), RU/EN localization.

### Changed

- CI workflow: real checks instead of echo stubs — installs dev
  requirements, runs pytest, byte-compiles all Python files.
- `CONTRIBUTING.md`: development setup and how to add training labels.

### Fixed

- Clicking the theme button crashed `applyLang` ("Cannot read properties
  of undefined (reading 'title')") because the button carried the
  `lang-btn` class without a `data-lang` attribute; language selectors now
  require `[data-lang]`.

## 0.1.0 — 2026

### Added

- The first release. Eskobar-app answers the question "which of these
  options is the Escobar one" — the choice that dooms the project. It
  ships a Naive Bayes baseline, a logistic-regression head over sentence
  embeddings on the server, and three quantized transformer heads that
  run fully in the browser via transformers.js (tiny / lite / full), so
  the demo works as a static GitHub Pages site with no backend.
- Dataset of 691 labeled situation pairs with a quality report
  (`docs/dataset-report.md`: 0 label noise, 0 same-label leakage).
