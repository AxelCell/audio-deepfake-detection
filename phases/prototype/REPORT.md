# Prototype: LFCC/MFCC + ResNeXt-style CNN

**Status:** working prototype, tag `v0.1-prototype`
**Dates:** built 2026-12-13, MFCC run and fusion finished 2026-12-14

Pulled forward from later phases for the first review. It follows the method
of Tahaoglu et al. (2025): cepstral front-ends, a ResNeXt classifier and
score-level fusion.

## What was built

| File | What it does |
|---|---|
| `src/features.py` | LFCC (20 linear filters) and MFCC (40 mel filters), 20 coefficients + deltas + delta-deltas, batched in torch |
| `scripts/extract_features.py` | Caches features for all 121,461 clips as float16 `.npy` |
| `src/dataset.py` | Batches from the cache; per-coefficient mean/std from the train set |
| `src/model.py` | CNN: stem, then 3 stages of 2 ResNeXt blocks (8 groups), global average pool, 2 logits. 138,082 parameters |
| `scripts/train.py` | Class-weighted cross-entropy, AdamW, cosine learning rate; dev EER every epoch; keeps the best |
| `src/metrics.py` | EER from the DET curve |
| `scripts/evaluate.py` | Pooled and per-attack EER; writes scores and the dev threshold |
| `scripts/fuse.py` | MLP score fusion fitted on dev, applied once to eval; mean fusion as a check |
| `src/inference.py`, `scripts/predict.py`, `app.py` | Scoring single files from the CLI and a Streamlit page |
| `scripts/export_model.py` | Packages a run into `models/<run>.pt` without machine paths |
| `scripts/plot_results.py` | The per-attack chart in the README |

## Results

All from the files in `artifacts/`. Single seed (1337), best checkpoint by dev EER.

| Run | Best epoch | Dev EER % | Eval EER % | Worst eval attack |
|---|---|---|---|---|
| LFCC | 5 | 1.453 | 5.576 | A17, 23.6% |
| MFCC | 5 | 2.465 | 10.782 | A17, 32.6% |
| MLP fusion of both | — | — | 6.093 | A17, 26.0% |
| Mean fusion of both | — | — | 6.814 | — |

Official eval baselines: B02 LFCC-GMM 8.09%, B01 CQCC-GMM 9.57%.

Training took 42–48 minutes per epoch on a laptop CPU (the last epoch was
shorter, at 23 minutes); see `artifacts/*/train_log.csv`.

## What we learned

- LFCC generalises better than MFCC to unseen attacks: better on 10 of 13,
  and far better on the voice-conversion attacks A18 and A19.
- MFCC is better on A10, A12 and A13, so the two do make different mistakes,
  which is what fusion needs.
- Fusion fitted on dev learns only from A01–A06. It improved 9 of 13 eval
  attacks but hurt A08 and A17–A19, so overall it lost to LFCC alone.

## Artifacts

`artifacts/` holds the dev and eval result JSONs and training logs for both
runs, the fusion result, and `pip_freeze.txt` with the exact package versions
(Windows 11, Python 3.12.9, CPU-only torch 2.15).
