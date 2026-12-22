"""Equal error rate.

Every number in the project flows through compute_eer, so it follows the
official ASVspoof 2019 evaluation script line for line, and the tests check
the two sanity cases: random scores give ~50%, perfectly separated give 0%.

Scores follow the ASVspoof convention: higher = more likely bona fide.
"""

import numpy as np


def det_curve(bonafide_scores, spoof_scores):
    """False rejection and false acceptance rates at every threshold."""
    bonafide_scores = np.asarray(bonafide_scores, dtype=np.float64)
    spoof_scores = np.asarray(spoof_scores, dtype=np.float64)
    n_bona, n_spoof = len(bonafide_scores), len(spoof_scores)

    all_scores = np.concatenate([bonafide_scores, spoof_scores])
    labels = np.concatenate([np.ones(n_bona), np.zeros(n_spoof)])
    order = np.argsort(all_scores, kind="mergesort")
    labels = labels[order]

    # Sweeping the threshold upwards: bona fide below it are falsely rejected,
    # spoofs above it are falsely accepted.
    bona_below = np.cumsum(labels)
    spoof_above = n_spoof - (np.arange(1, len(all_scores) + 1) - bona_below)

    frr = np.concatenate([[0.0], bona_below / n_bona])
    far = np.concatenate([[1.0], spoof_above / n_spoof])
    thresholds = np.concatenate([[all_scores[order[0]] - 0.001], all_scores[order]])
    return frr, far, thresholds


def compute_eer(bonafide_scores, spoof_scores):
    """Return (eer, threshold). EER is a fraction: 0.05 means 5%."""
    frr, far, thresholds = det_curve(bonafide_scores, spoof_scores)
    i = np.argmin(np.abs(frr - far))
    return float(np.mean([frr[i], far[i]])), float(thresholds[i])
