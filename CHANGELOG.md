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

- Refreshed all README screenshots against the current UI (compact layout,
  model/head switches, fixed dark theme) and added dark-theme and
  phone-layout captures; regeneration is reproducible via
  `scripts/shots.mjs` (documented in `docs/screenshots/README.md`).
- Social/metadata tags in the Pages build: meta description, Open Graph
  (with a 1200x630 `og-image.png` deployed to the Pages root), twitter
  card, and per-scheme `theme-color` for mobile browser chrome.
- README badges (license, CI, live demo) per the house README template;
  repository metadata completed: homepage link to the live demo and
  topics (machine-learning, nlp, onnx, transformers-js, …).
- System-following theme: three modes (auto / light / dark, default auto)
  cycled by the theme button; auto follows `prefers-color-scheme` live via
  a matchMedia listener, an inline head script applies the theme before
  first paint (no flash), tooltips are localized.
- Compact UI: tighter spacing across header, panels, option rows, verdict
  and history (desktop body padding 48px → 28px, panel 24px → 18px).
- Responsive layout: phone (≤640px) and tablet (641–1024px) breakpoints,
  single-column phone layout with full-width controls, 44px touch targets
  and 16px inputs on coarse pointers (no iOS zoom-on-focus). Verified with
  playwright at 390×844 / 768×1024 / 1280×800 in both color schemes.
- Test suite: 42 pytest tests covering the NB model, all classification
  heads (logreg and MLP, including int8 quantization, temperature-scaling
  and head-artifact-sync regressions), dataset quality (label noise,
  leakage), and the HTTP server routing.
- `requirements.txt` (runtime), `requirements-ml.txt` (training),
  `requirements-dev.txt` (tests) with pinned versions.
- `train_all.py`: one command rebuilds everything — dataset, NB model,
  server head, three browser logreg heads, three MLP heads, calibration,
  then runs the tests.
- MLP classification heads (`MLPHead` in `browser_model.py`,
  `train_mlp_heads.py`): one hidden layer with early stopping on the
  validation split; honest test accuracy 68.2% / 72.8% / 81.5% (tiny /
  lite / full) vs 68.8% / 72.3% / 80.3% for logreg. Selectable in the web
  UI next to the model choice; weights live in `web/head*_mlp.json`.
- `calibrate_heads.py`: temperature scaling fitted on a held-out split for
  all six heads; per-head temperatures are stored in `web/head*.json` and
  applied both in Python and in the browser (`web/index.html`).
- `finetune_encoder.py`: end-to-end fine-tune of the e5-small encoder with
  a classification head (best epoch chosen by validation accuracy).
  Honest TEST 72.3% vs 68.8% for the frozen logreg head on the same split
  (+3.5 p.p.); details and limitations in `docs/finetune.md`, metrics in
  `models/e5-small-ft/metrics.json` (weights gitignored, see .gitignore).
- Sarcasm robustness eval: `sarcasm_eval.json` (200 EN headlines from the
  public Sarcasm Headlines Dataset + 22 hand-written RU situations),
  `evaluate_sarcasm.py`, honest findings in `docs/sarcasm-report.md`
  (both NB and logreg take sarcasm literally in ~40–50% of cases).
- DVC pipeline (`dvc.yaml`, `params.yaml`, `.dvc/`), model registry
  (`scripts/register_model.py` → `models/registry.json`) and a manual
  GitHub Actions pipeline (`.github/workflows/pipeline.yml`); usage in
  `docs/dvc.md` and CONTRIBUTING.md.
- `Dockerfile` + `.dockerignore`: the server runs in a container
  (`docker build` verified; image ~285 MB).
- Web app: theme toggle (auto/light/dark, persisted in localStorage), shareable
  `?options=` links, result export to JSON, classification history
  (last 10, persisted, click to re-run), RU/EN localization, Logreg/MLP
  head switch.

### Changed

- CI workflow: real checks instead of echo stubs — installs dev
  requirements, runs pytest, byte-compiles all Python files.
- `CONTRIBUTING.md`: development setup, how to add training labels, and
  the DVC / pipeline / registry workflow.
- `LogregHead.load()` now prefers `browser_head.json` (the artifact kept
  in sync with `web/head.json`) over the npz fallback.

### Fixed

- The "third option" plate in the Escobar verdict used `background:
  var(--ink)`; in dark theme --ink flips light, producing a white plate
  with yellow text (~1.3:1 WCAG). The dark block now pins the light-theme
  appearance (dark plate, yellow text, pink span). A full-page WCAG audit
  walking every text node (verdict, results, history, status, error) now
  reports 0 contrast problems in both themes.
- The keyboard focus ring in dark theme was near-white (`var(--ink)`),
  reading as a stray white frame around focused controls (also triggered
  by mouse clicks in Safari). Dark theme now uses the brand yellow for
  the focus ring — same "engaged" semantics as .active states; light
  theme keeps the dark ink ring. Verified on blue and yellow buttons.
- Pressing buttons in dark theme looked broken: hover/active/disabled
  shadows used `var(--ink)`, which is light in dark mode, while rest
  shadows are black — hovering flipped the shadow from black to
  near-white. Press states now use a new `--edge` variable (#141414 light,
  #000000 dark) matching the rest shadow; verified computed styles in
  rest/hover/active in both themes.
- Dark theme had white text on accent surfaces (WCAG ~1.25:1 on yellow):
  in dark mode `--ink` turns light, and active lang/head/model buttons,
  btn-go, btn-add, status and error inherited it on light yellow/blue/red
  backgrounds. The dark-theme block now pins dark ink (#141414) on every
  accent surface; measured WCAG ratios ≥4.5 everywhere in both themes.
- Switching the Logreg/MLP head shifted the model-switch row by 1–2px:
  the accuracy text ('80.3%' vs '81.5%') changed width with proportional
  digits, resizing the button. `.model-meta` now uses tabular numerals;
  verified stable over repeated switches at phone/tablet/desktop widths.
- CI was red: `server.get_model()` picked the BGE path in environments
  without torch (bge_model imports torch lazily inside `get_encoder()`, so
  the head loaded fine on numpy) and then crashed with a 500 on the first
  predict. The server now probes `sentence_transformers` before committing
  to BGE, supports `ESCOBAR_FORCE_NB=1`, and the server tests force the NB
  fallback deterministically; a regression test simulates the missing
  dependency.
- Clicking the theme button crashed `applyLang` ("Cannot read properties
  of undefined (reading 'title')") because the button carried the
  `lang-btn` class without a `data-lang` attribute; language selectors now
  require `[data-lang]`.
- `browser_head.npz` could silently go stale (it once held a 384-d head
  from a different model, without temperature, while the json was
  re-synced). `train_all.py` now rebuilds both artifacts from the
  calibrated `web/head.json` after calibration, and
  `test_browser_head_artifacts_stay_in_sync` guards the invariant.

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
