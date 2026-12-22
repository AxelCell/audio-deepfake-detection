"""Read cached features (from scripts/extract_features.py) and make batches.

The whole train split is ~1.2 GB as float16, so it is loaded into RAM once and
batches are sliced from it - much faster on a CPU than a DataLoader reading
25,000 small files every epoch.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


def feature_dir(config, front_end):
    return Path(config["paths"]["features"]) / front_end


def load_split(config, front_end, split, in_memory=True):
    """Return (features float16 [N, F, T], DataFrame with utt_id/label/system_id)."""
    d = feature_dir(config, front_end)
    if not (d / f"{split}.done").exists():
        raise FileNotFoundError(
            f"{d / split}.npy is missing or incomplete.\n"
            f"Run: python scripts/extract_features.py --front-end {front_end} --splits {split}")
    feats = np.load(d / f"{split}.npy", mmap_mode="r")
    if in_memory:
        feats = np.asarray(feats)
    return feats, pd.read_csv(d / f"{split}.csv", dtype={"system_id": str})


def feature_stats(config, front_end, train_feats):
    """Per-row mean and std over the TRAIN split only, cached to stats.npz.

    Using train statistics for dev and eval too is deliberate: computing them
    on eval would leak information about the test set into the model.
    """
    path = feature_dir(config, front_end) / "stats.npz"
    if path.exists():
        s = np.load(path)
        return s["mean"], s["std"]
    sample = train_feats[:: max(1, len(train_feats) // 4000)].astype(np.float32)
    mean = sample.mean(axis=(0, 2))
    std = sample.std(axis=(0, 2)) + 1e-5
    np.savez(path, mean=mean, std=std)
    return mean, std


def make_batch(feats, idx, mean, std):
    """float16 rows -> normalised float32 tensor of shape (B, 1, F, T)."""
    x = (feats[idx].astype(np.float32) - mean[None, :, None]) / std[None, :, None]
    return torch.from_numpy(x).unsqueeze(1)
