# Contributing

Thanks for looking at eskobar-app.

## Before you open a pull request

- **Open an issue first** for anything larger than a fix. A design that is
  discussed in an issue costs less than a design that is discovered to be
  wrong after it is built.
- **One concern per pull request.** A fix and a refactor are two pull
  requests.
- **Match the existing code.** Read a file in full before changing it, and
  follow the conventions you find there rather than the ones you would
  choose.

## House rules for the pull request

- `README.md` still describes what the project actually does. If your change
  alters the behaviour, the README changes in the same pull request.
- `CHANGELOG.md` has an entry, if the change is visible to a user.
- New behaviour comes with a test.
- No new dependency without a reason written down next to it.
- No emojis, in any file. The house style bans them and the checker fails
  the build.

## Running the checks

```bash
echo 'replace with the test command'
```

The house-style check runs in CI on every pull request. To run it locally:

```bash
python3 scripts/housecheck.py --strict .
```

## Commit messages

```
<area>: <what changed, in the imperative>

<why it changed, and what it rules out>
```

The subject says what the change does. The body says why, and it is the part
that matters: a commit message is the only place the reasoning survives
after everyone has forgotten it.

## Code of conduct

By participating you agree to abide by the
[Code of Conduct](../CODE_OF_CONDUCT.md).

## Development setup

```bash
python -m pip install -r requirements-dev.txt   # core + pytest
python -m pytest tests/ -q                      # 21 tests, no torch needed
python server.py                                # local UI on :8777
python -m http.server 8778 --directory web      # browser build on :8778
```

The optional ML stack (`requirements-ml.txt`) enables the server-side BGE
backend and browser-head retraining; the test suite runs without it.

## Adding training labels

1. Put new `{"text": ..., "label": ...}` examples in a JSON file
   (labels: `норм`, `так себе`, `хуйня`). Prefer contrast pairs: the same
   situation with a different outcome gets a different label.
2. `python add_living.py your_batch.json` — dedupes against existing data.
3. `python evaluate_dataset.py` — check the report for label noise and
   train/test leakage before retraining.
4. Retrain: `python train_bge_head.py` (server) and
   `python eval_browser.py --final` per browser model (see AGENTS.md).
5. `python -m pytest tests/ -q` and `python eval_bge.py` must stay green.
