# PROGRESS

Updated whenever a phase closes or a milestone lands.

| Phase | Weeks | Status | Tag | Key result | Report |
|---|---|---|---|---|---|
| 1 | 1–3 | **complete** | `phase-1-complete` | dataset verified, first figure | `phases/phase-1/REPORT.md` |
| 2 | 4–5 | **partly done** (prototype) | `v0.1-prototype` | LFCC + MFCC cached; CQCC open | `phases/prototype/REPORT.md` |
| 3 | 6–8 | **partly done** (prototype) | `v0.1-prototype` | eval EER 5.58% (LFCC); min t-DCF and log-mel baseline open | `phases/prototype/REPORT.md` |
| 4 | 9–11 | not started | — | — | — |
| 5 | 12–14 | not started | — | — | — |
| 6 | 15–16 | first fusion run only | — | LFCC+MFCC fusion 6.09%, worse than LFCC alone | `phases/prototype/REPORT.md` |
| 7 | 17–18 | not started | — | — | — |
| 8 | 19–20 | Streamlit demo built early | — | `app.py` | — |

## Prototype, 2026-12-14

Pulled forward from phases 2, 3, 6 and 8 for the first review: LFCC and MFCC
front-ends, a CNN with ResNeXt-style blocks, training with dev-EER early
stopping, evaluation per attack, score fusion, a command-line predictor and a
Streamlit demo. The trained models are packaged in `models/` so the demo runs
on a fresh clone without the dataset.

| Run | Dev EER % | Eval EER % |
|---|---|---|
| LFCC | 1.453 | 5.576 |
| MFCC | 2.465 | 10.782 |
| LFCC + MFCC, MLP fusion | — | 6.093 |

Official baselines on eval: B02 LFCC-GMM 8.09%, B01 CQCC-GMM 9.57%.

## Still open

1. **CQCC front-end** and three-way fusion.
2. **min t-DCF** alongside EER.
3. **Attack A17** (23.6% EER for LFCC). Augmentation is the planned fix.
4. **Fusion** is fitted on dev, which only has A01–A06, so it hurts the
   voice-conversion attacks A17–A19.
5. **Log-mel baseline run**, so experiment E1 compares every front-end.
6. **Seed spread.** Every number above comes from a single seed.
7. Carried from phase 1: the literature notes, and the other members running
   the pipeline on their own machines.
