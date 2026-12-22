"""Tests for the packaged models and the Detector. No dataset needed."""

import numpy as np
import pytest
import soundfile as sf
import torch

from src.inference import MODELS_DIR, Detector, package
from src.model import build_model
from src.utils import load_config


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture
def clip(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "clip.wav"
    sf.write(path, (0.1 * rng.standard_normal(16000 * 2)).astype(np.float32), 16000)
    return path


def test_package_round_trip_gives_identical_scores(config, tmp_path, clip):
    torch.manual_seed(0)
    model = build_model(config)
    ckpt = {"model": model.state_dict(), "front_end": "lfcc", "epoch": 1, "dev_eer": 50.0}
    n_rows = config["features"]["lfcc"]["n_coeffs"] * 3
    pkg = package(ckpt, config, np.zeros(n_rows), np.ones(n_rows), threshold=0.0)

    path = tmp_path / "model.pt"
    torch.save(pkg, path)
    a = Detector(pkg).score(clip)
    b = Detector(torch.load(path, weights_only=True)).score(clip)
    assert a == b
    assert a[2] in ("REAL", "FAKE")
    assert 0.0 <= a[1] <= 1.0


def test_package_holds_no_machine_paths(config):
    ckpt = {"model": build_model(config).state_dict(), "front_end": "lfcc", "epoch": 1, "dev_eer": 1.0}
    pkg = package(ckpt, config, np.zeros(60), np.ones(60), threshold=0.0)
    assert config["repo_root"] not in repr({k: v for k, v in pkg.items() if k != "model"})


@pytest.mark.parametrize("run", ["lfcc_resnext", "mfcc_resnext"])
def test_shipped_models_load_and_score(run, clip):
    path = MODELS_DIR / f"{run}.pt"
    if not path.exists():
        pytest.skip(f"{path.name} not in this checkout")
    detector = Detector(torch.load(path, weights_only=True))
    _, p_real, label = detector.score(clip)
    assert label in ("REAL", "FAKE")
    assert 0.0 <= p_real <= 1.0



@pytest.mark.parametrize(
    "score,p_real,threshold,label,confidence",
    [

        (0.5, 0.3, 0.25, "REAL", 0.3),
        (0.25, 0.3, 0.25, "REAL", 0.3),
        (0.2, 0.3, 0.25, "FAKE", 0.7),
    ],
)
def test_verdict_for_score(score, p_real, threshold, label, confidence):
    from src.inference import verdict_for_score

    assert verdict_for_score(score, p_real, threshold) == (label, confidence)
