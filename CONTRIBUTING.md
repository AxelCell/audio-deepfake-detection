# Contributing

Thanks for wanting to help. This started as a university project, and several
parts of the plan are still open. The roadmap table in the README lists them.

## Before you start

1. **Open an issue first** and say which task you are taking, so two people
   don't build the same thing. For a small fix, a pull request on its own is
   fine.
2. **Fork, then branch** from `main`: `feat/cqcc`, `fix/predict-mono`, and so on.

## Set up

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build from pytorch.org
pip install -r requirements.txt
pytest -q
```

You do not need the dataset to work on the code, tests, demo or docs. Anything
that trains or evaluates needs ASVspoof 2019 LA: `python scripts/download.py`
(7.1 GB), then `python scripts/verify.py`, which must exit 0.

## House rules

These keep results trustworthy. Pull requests that break them will be asked to change.

- **Settings go in `config.yaml`**, never as numbers typed into a `.py` file.
  If a value changes what a feature looks like or what the model learns, it
  belongs in the config.
- **Code lives once, in `src/`.** Scripts in `scripts/` are thin command-line
  wrappers around it.
- **Never tune on eval.** Thresholds, fusion weights, early stopping and model
  choice all use the dev set. Eval is scored once, at the end.
- **Report EER (and min t-DCF), not accuracy.** The data is about 1 real to
  8.8 fake.
- **Never commit audio, datasets, cached features or checkpoints.** The
  `.gitignore` already blocks them. A trained model may go in `models/` only
  through `scripts/export_model.py`, which strips machine-specific paths.
- **Every new function gets a test** in `tests/`, and tests must pass
  without the dataset. Build tiny synthetic inputs instead; see
  `tests/test_basics.py` for how.
- **Results need evidence.** A new number in the README must come from a file
  in `phases/<phase>/artifacts/` produced by a script in this repo. An
  improvement smaller than the spread across seeds is not an improvement.

## Pull requests

- Keep one change per pull request, and describe what changed and why.
- Run `pytest -q` before pushing. GitHub runs it again on every pull request.
- If the change affects results, include the before/after EER and the command
  that produced it.

## Questions

Open an issue with the `question` label.
