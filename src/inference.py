"""Load a trained detector and score audio files. Used by predict.py and app.py.

A detector can come from two places:

- a training run on this machine: checkpoints/<run>/best.pt, plus the feature
  statistics in features/<front_end>/stats.npz and the dev threshold in
  results/<run>/dev_results.json;
- a packaged model in models/<run>.pt, made by scripts/export_model.py. It
  holds everything in one file, so it works on a fresh clone with no dataset.

A local training run wins if both exist.
"""

import json
from pathlib import Path

import numpy as np
import torch

from src.audio import fix_length, load_audio, normalise
from src.features import Cepstral
from src.model import bonafide_score, build_model

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def package(ckpt, config, mean, std, threshold, eval_eer=None):
    """Everything needed to run a model, as plain tensors and values.

    Only the settings the model needs are kept. The full config holds absolute
    paths from the machine it was trained on, which must not be published.
    """
    front_end = ckpt["front_end"]
    return {
        "model": ckpt["model"],
        "model_config": dict(config["model"]),
        "audio": dict(config["audio"]),
        "front_end": front_end,
        "feature_settings": dict(config["features"][front_end]),
        "mean": torch.as_tensor(np.asarray(mean), dtype=torch.float32),
        "std": torch.as_tensor(np.asarray(std), dtype=torch.float32),
        "threshold": float(threshold),
        "epoch": int(ckpt["epoch"]),
        "dev_eer_percent": float(ckpt["dev_eer"]),
        "eval_eer_percent": None if eval_eer is None else float(eval_eer),
    }


def _package_from_run(config, run):
    ckpt_path = Path(config["paths"]["checkpoints"]) / run / "best.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, weights_only=False)
    stats = np.load(Path(config["paths"]["features"]) / ckpt["front_end"] / "stats.npz")
    results = Path(config["paths"]["results"]) / run
    dev = results / "dev_results.json"
    if not dev.exists():
        raise FileNotFoundError(f"{dev} is missing. Run: python scripts/evaluate.py --run {run} --split dev")
    evaluation = results / "eval_results.json"
    eval_eer = json.loads(evaluation.read_text())["eer_percent"] if evaluation.exists() else None
    return package(ckpt, ckpt["config"], stats["mean"], stats["std"],
                   json.loads(dev.read_text())["threshold"], eval_eer)



def verdict_for_score(score, p_real, threshold):
    """Return (label, confidence in that label).

    The label compares the raw bonafide score with its threshold, which
    need not correspond to p(real) = 50%, so a REAL verdict can have a
    p(real) below 50%. Callers should show score and threshold too.
    """
    if score >= threshold:
        return "REAL", float(p_real)
    return "FAKE", float(1.0 - p_real)


class Detector:
    def __init__(self, pkg, source=""):
        self.info = pkg
        self.source = source
        self.threshold = pkg["threshold"]
        self.model = build_model({"model": pkg["model_config"]})
        self.model.load_state_dict(pkg["model"])
        self.model.eval()
        self.extractor = Cepstral({"audio": pkg["audio"], "features": {pkg["front_end"]: pkg["feature_settings"]}},
                                  pkg["front_end"])
        self.mean = pkg["mean"][None, :, None]
        self.std = pkg["std"][None, :, None]
        audio = pkg["audio"]
        self.n_samples = int(round(audio["duration_seconds"] * audio["sample_rate"]))

    @classmethod
    def load(cls, config, run="lfcc_resnext"):
        pkg = _package_from_run(config, run)
        if pkg is not None:
            return cls(pkg, f"checkpoints/{run}/best.pt")
        packaged = MODELS_DIR / f"{run}.pt"
        if packaged.exists():
            return cls(torch.load(packaged, weights_only=True), f"models/{run}.pt")
        raise FileNotFoundError(f"no model called {run!r}: neither checkpoints/{run}/best.pt "
                                f"nor models/{run}.pt exists")

    def score(self, path):
        """Return (score, P(real), 'REAL' or 'FAKE') for one audio file."""
        audio = self.info["audio"]
        wav = load_audio(path, audio["sample_rate"])
        wav = fix_length(normalise(wav, audio["normalise"]), self.n_samples, audio["pad_mode"])
        with torch.no_grad():
            feats = self.extractor(torch.from_numpy(wav)[None])
            logits = self.model(((feats - self.mean) / self.std).unsqueeze(1).float())
        score = bonafide_score(logits).item()
        p_real = torch.softmax(logits, dim=1)[0, 0].item()
        return score, p_real, ("REAL" if score >= self.threshold else "FAKE")
