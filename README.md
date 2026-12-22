# Deepfake Voice Detection

[![tests](https://github.com/AxelCell/audio-deepfake-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/AxelCell/audio-deepfake-detection/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/tested%20on-python%203.12-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Deciding whether a speech recording is **real** (a human, *bona fide*) or
**fake** (made by AI text-to-speech or voice conversion, *spoof*), using the
ASVspoof 2019 Logical Access dataset.

B.Tech major project · Team **MP2026CSE309** · Graphic Era Deemed to be University
Supervisor: **Dr. Vidit Kumar**

> **Status: working prototype.** A lightweight CNN with ResNeXt-style blocks
> on LFCC features reaches **5.58% EER** on the 71,237-clip eval set, whose
> attacks (A07–A19) it never saw in training. The official LFCC-GMM baseline
> scores 8.09%. The trained model ships in this repo, so the demo runs
> without the 7 GB dataset. Several phases of the plan are still open, and
> contributions are welcome: see [Roadmap](#roadmap--open-work).

---

## Try it in five minutes (no dataset needed)

```bash
git clone https://github.com/AxelCell/audio-deepfake-detection
cd audio-deepfake-detection
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux

# Install PyTorch first (CPU is enough to run the demo):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

pytest -q                           # 32 tests, about a minute
streamlit run app.py                # web demo: upload a WAV or FLAC
python scripts/predict.py my_clip.wav   # or from the command line
```

The model's input is 4 seconds of 16 kHz audio. Longer clips are trimmed and
shorter ones repeated. It has only heard ASVspoof recordings, so audio from
other microphones, with noise or compression, is outside what it learned.
That is a known limitation (see the roadmap).

---

## Results

Scored on the ASVspoof 2019 LA **eval** set (71,237 clips, attacks A07–A19
never seen in training). EER = equal error rate; lower is better. The decision
threshold is always chosen on the dev set, never on eval.

| System | Features | Dev EER % | Eval EER % |
|---|---|---|---|
| Official baseline B01 (GMM) | CQCC | — | 9.57 |
| Official baseline B02 (GMM) | LFCC | — | 8.09 |
| **Ours: CNN, ResNeXt-style blocks** | **LFCC** | **1.45** | **5.58** |
| Ours: same network | MFCC | 2.47 | 10.78 |
| Ours: LFCC + MFCC, MLP score fusion | both | — | 6.09 |
| Ours: LFCC + MFCC, mean score fusion | both | — | 6.81 |

![Per-attack eval EER, LFCC vs MFCC](figures/eval_eer_per_attack.png)

What the numbers say:

- **LFCC beats MFCC overall**, and by the widest margin on the voice-conversion
  attacks A17–A19. LFCC spaces its filters evenly up to 8 kHz, and that is
  where vocoder artefacts tend to sit. MFCC squeezes those frequencies together.
- **A17 is the weak spot** (23.6% EER). It is a voice-conversion attack using
  a waveform-filtering vocoder, so its artefacts look unlike anything in
  training.
- **Fusion did not help yet.** The fusion MLP is fitted on the dev set, which
  only contains attacks A01–A06. It improved 9 of 13 eval attacks but made
  the voice-conversion ones worse. Fitting it differently is an open task.

Model size: 138,082 parameters. Training: about 45 min per epoch on a laptop
CPU, best checkpoint at epoch 5. The raw result files are in
[`phases/prototype/artifacts/`](phases/prototype/artifacts/), together with the
exact package versions used.

---

## How it works

```
audio (.flac/.wav) ──► 16 kHz, peak-normalised, fixed to 4 s
                   ──► LFCC: STFT → 20 linear triangular filters → log → DCT
                       → 20 coefficients + deltas + delta-deltas = 60 × 401 grid
                   ──► CNN: stem → 3 stages of ResNeXt blocks (grouped convs, 8 groups)
                       → global average pool → 2 logits (real, fake)
                   ──► score = logit_real − logit_fake;  REAL if score ≥ dev threshold
```

The approach follows Tahaoglu et al. (2025), *Knowledge-Based Systems* 323,
113726: cepstral front-ends, a ResNeXt classifier, and score-level fusion.

---

## Reproduce everything (needs the dataset)

```bash
python scripts/download.py                       # ~7.1 GB, resumes if interrupted
python scripts/verify.py                         # must exit 0: all 121,461 files present
python scripts/extract_features.py --front-end lfcc   # caches features (~5 GB per front-end)
python scripts/train.py --front-end lfcc         # hours on CPU; --limit 2000 --epochs 1 for a smoke test
python scripts/evaluate.py --run lfcc_resnext --split dev
python scripts/evaluate.py --run lfcc_resnext --split eval
python scripts/fuse.py --runs lfcc_resnext mfcc_resnext   # after doing the same for mfcc
python scripts/export_model.py --run lfcc_resnext         # writes models/lfcc_resnext.pt
python scripts/plot_results.py                   # redraws the chart above
python scripts/predict.py --demo                 # 4 real + 4 fake eval clips
```

Every setting that affects a result lives in [`config.yaml`](config.yaml),
never in the code.

---

## Repository map

```
config.yaml           every setting that affects a result
app.py                Streamlit web demo
models/               packaged trained models (small, committed)
src/
  utils.py            config loading, seeds, logging
  protocol.py         read ASVspoof label files
  audio.py            load and prepare waveforms
  features.py         log-mel, LFCC and MFCC
  dataset.py          batches from cached features
  model.py            the ResNeXt-style CNN
  metrics.py          EER and DET curve
  inference.py        load a model and score a file
  plots.py            figures
scripts/              download, verify, extract, train, evaluate, fuse, predict, export, plot
tests/                pytest; runs without the dataset
phases/               what each phase did, and its result files
docs/                 ownership notes and literature notes
figures/              committed PNGs
data/ features/ results/ checkpoints/    gitignored
```

---

## Roadmap / open work

The project is planned in eight phases. Phase 1 is complete, and parts of
phases 2–3 were pulled forward to build this prototype. Everything below is
open. If you want to help, read [CONTRIBUTING.md](CONTRIBUTING.md) and open an
issue saying which item you are taking.

| Area | Task | Needs dataset / GPU |
|---|---|---|
| Features | CQCC front-end, the third feature in the paper | dataset |
| Metrics | min t-DCF next to EER, using the official ASV scores | dataset |
| Baseline | Log-mel baseline run, so experiment E1 has all front-ends | dataset |
| Robustness | Data augmentation (noise, codecs, RawBoost) to improve A17 and real-world uploads | dataset, GPU helps |
| Fusion | Fit the fusion without over-trusting dev-only attacks (e.g. cross-validation, logistic regression) | dataset |
| Experiments | E2–E6: augmentation, model size, clip length, loss, fusion, each with seed spread | dataset, GPU helps |
| Generalisation | Cross-dataset test (ASVspoof 2021 LA/DF, In-the-Wild) | other datasets |
| Demo | Host the Streamlit app online (e.g. Hugging Face Spaces) | neither |
| Engineering | Run training on GPU when available; Docker image | neither |

The six experiments the plan is built around:

| No. | What changes | Question |
|---|---|---|
| E1 | Front-end: log-mel vs LFCC vs MFCC vs CQCC | Which representation shows fake artefacts best? |
| E2 | Augmentation: SpecAugment, noise, codecs | Does it help on unseen conditions? |
| E3 | Model size | Does more capacity help or overfit? |
| E4 | Input length: 2 s vs 4 s vs full | How much audio is needed? |
| E5 | Loss: BCE vs weighted BCE vs focal | How to handle the 1 : 8.8 class imbalance? |
| E6 | Fusing the best systems | Do they make different mistakes? |

We report **EER** (and, once it is in, **min t-DCF**), never accuracy. The
data is about 1 real to 8.8 fake, so a model that always answers "fake" would
score about 90% accuracy while being useless.

---

## Dataset

**ASVspoof 2019, Logical Access (LA)**: https://datashare.ed.ac.uk/handle/10283/3336
Licence: Open Data Commons Attribution. 16 kHz mono FLAC. `LA.zip` is 7.12 GB.
The audio is not in this repository.

| Partition | Real | Fake | Total | Attacks |
|---|---|---|---|---|
| train | 2,580 | 22,800 | 25,380 | A01–A06 |
| dev | 2,548 | 22,296 | 24,844 | A01–A06 |
| eval | 7,355 | 63,882 | 71,237 | A07–A19 |

![Real versus fake, log-mel spectrograms](figures/first_look.png)

A real recording (left) beside an AI-generated one (right), from the training
set. The real clip has a noise floor during silence where the fake is nearly
black, and the fake's harmonics are more regular.

### Citation

> Yamagishi, Junichi; Todisco, Massimiliano; Sahidullah, Md; Delgado, Héctor;
> Wang, Xin; Evans, Nicolas; Kinnunen, Tomi; Lee, Kong Aik; Vestman, Ville;
> Nautsch, Andreas. (2019). *ASVspoof 2019: The 3rd Automatic Speaker
> Verification Spoofing and Countermeasures Challenge database*, [sound].
> University of Edinburgh. The Centre for Speech Technology Research (CSTR).
> https://doi.org/10.7488/ds/2555

> Todisco, M., Wang, X., Vestman, V., Sahidullah, M., Delgado, H., Nautsch, A.,
> Yamagishi, J., Evans, N., Kinnunen, T., Lee, K.A. (2019). *ASVspoof 2019:
> Future Horizons in Spoofed and Fake Audio Detection.* Proc. Interspeech 2019.

> Tahaoglu et al. (2025). *Knowledge-Based Systems* 323, 113726.
> LFCC/MFCC/CQCC front-ends, ResNeXt classifiers and MLP score fusion; the
> approach this project follows.

---

## Team

| Member | Area |
|---|---|
| Aishwary Bisht | Repo, configs, training loop, fusion |
| Pranjal | Data pipeline, dataset class, model, tests |
| Prateek Kukreti | Dataset acquisition, feature caching, metrics, evaluation |
| Tania Sharma | LFCC/MFCC features, visualisation, prediction and web demo |

Licensed under the [MIT License](LICENSE).
