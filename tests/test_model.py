"""Tests for phase 2-3 code: LFCC/MFCC, the EER metric and the model.

Like test_basics.py, none of these need the dataset.
"""

import numpy as np
import pytest
import torch

from src.features import Cepstral, expected_n_frames, linear_filterbank
from src.metrics import compute_eer
from src.model import bonafide_score, build_model
from src.utils import load_config


@pytest.fixture(scope="module")
def config():
    return load_config()


# --- features.py: LFCC / MFCC ---

@pytest.mark.parametrize("front_end", ["lfcc", "mfcc"])
def test_cepstral_shape_matches_prediction(config, front_end):
    n = int(config["audio"]["duration_seconds"] * config["audio"]["sample_rate"])
    out = Cepstral(config, front_end)(torch.randn(3, n))
    s = config["features"][front_end]
    assert out.shape == (3, s["n_coeffs"] * 3, expected_n_frames(n, config, front_end))


@pytest.mark.parametrize("front_end", ["lfcc", "mfcc"])
def test_cepstral_is_finite_on_silence(config, front_end):
    out = Cepstral(config, front_end)(torch.zeros(1, 16000))
    assert torch.isfinite(out).all()


def test_linear_filters_are_evenly_spaced_triangles():
    bank = linear_filterbank(20, 512, 16000, 0, 8000)
    assert bank.shape == (20, 257)
    assert bank.max() <= 1.0 and bank.min() >= 0.0
    peaks = bank.argmax(axis=1)
    assert np.all(np.diff(peaks) > 0)                      # in order, low to high
    assert np.ptp(np.diff(peaks)) <= 1                     # equal steps in Hz


# --- metrics.py: the two sanity checks every EER must pass ---

def test_eer_is_zero_when_perfectly_separated():
    eer, _ = compute_eer(np.array([5.0, 6.0, 7.0]), np.array([-3.0, -2.0, -1.0]))
    assert eer == 0.0


def test_eer_is_about_half_for_random_scores():
    rng = np.random.default_rng(0)
    eer, _ = compute_eer(rng.normal(size=20000), rng.normal(size=20000))
    assert abs(eer - 0.5) < 0.02


def test_eer_is_one_when_scores_are_flipped():
    eer, _ = compute_eer(np.array([-3.0, -2.0]), np.array([2.0, 3.0]))
    assert eer == 1.0


# --- model.py ---

def test_model_outputs_two_logits_for_any_length(config):
    model = build_model(config).eval()
    for frames in (401, 201):
        logits = model(torch.randn(2, 1, 60, frames))
        assert logits.shape == (2, 2)
        assert bonafide_score(logits).shape == (2,)
