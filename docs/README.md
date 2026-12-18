# Docs

- [architecture.md](architecture.md) — how the three inference backends fit together.
- [dataset-report.md](dataset-report.md) — dataset quality assessment: duplicates,
  label noise, train/test leakage, diversity, class separability
  (regenerate: `python evaluate_dataset.py`).
- [dvc.md](dvc.md) — DVC pipeline, params, model registry, manual CI training.
- [finetune.md](finetune.md) — end-to-end encoder fine-tune: setup, honest
  metrics (72.3% vs 68.8% frozen), artifacts, limitations.
- [sarcasm-report.md](sarcasm-report.md) — how NB and logreg react to sarcasm
  (regenerate: `python evaluate_sarcasm.py`).
- [screenshots/](screenshots/) — UI captures referenced from the README.

Product truth lives in [../PRODUCT.md](../PRODUCT.md), the visual system in
[../DESIGN.md](../DESIGN.md), agent context in [../AGENTS.md](../AGENTS.md).
