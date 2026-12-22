"""Compute LFCC or MFCC for every clip once and cache it to disk.

    python scripts/extract_features.py                    # front-end from config.yaml
    python scripts/extract_features.py --front-end mfcc
    python scripts/extract_features.py --splits train dev

Writes features/<front_end>/<split>.npy (float16, shape N x 60 x 401) and a
matching <split>.csv with the utterance ids and labels in the same row order.
Training reads these instead of decoding 25,000 .flac files every epoch.
"""

import os
import sys

# Same fix as inspect.py: put the repo root first so `src` imports work.
sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse                                              # noqa: E402
import logging                                               # noqa: E402
import time                                                  # noqa: E402
from pathlib import Path                                     # noqa: E402

import numpy as np                                           # noqa: E402
import torch                                                 # noqa: E402

from src.audio import fix_length, load_audio, normalise      # noqa: E402
from src.features import Cepstral, expected_n_frames         # noqa: E402
from src.protocol import load_protocol                       # noqa: E402
from src.utils import load_config, setup_logging             # noqa: E402


class WaveformSet(torch.utils.data.Dataset):
    """Loads, normalises and fixes the length of each clip. Runs in workers."""

    def __init__(self, paths, config):
        self.paths = list(paths)
        audio = config["audio"]
        self.sr = audio["sample_rate"]
        self.n = int(round(audio["duration_seconds"] * self.sr))
        self.norm = audio["normalise"]
        self.pad = audio["pad_mode"]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        wav = load_audio(self.paths[i], self.sr)
        return torch.from_numpy(fix_length(normalise(wav, self.norm), self.n, self.pad))


def extract_split(split, front_end, config, batch_size, workers):
    out_dir = Path(config["paths"]["features"]) / front_end
    out_dir.mkdir(parents=True, exist_ok=True)
    npy, csv, done = out_dir / f"{split}.npy", out_dir / f"{split}.csv", out_dir / f"{split}.done"
    if done.exists():
        logging.info("%s/%s already cached, skipping", front_end, split)
        return

    df = load_protocol(split, config)
    extractor = Cepstral(config, front_end)
    n_samples = int(round(config["audio"]["duration_seconds"] * config["audio"]["sample_rate"]))
    n_rows = config["features"][front_end]["n_coeffs"] * (3 if config["features"][front_end]["deltas"] else 1)
    shape = (len(df), n_rows, expected_n_frames(n_samples, config, front_end))

    out = np.lib.format.open_memmap(npy, mode="w+", dtype=np.float16, shape=shape)
    loader = torch.utils.data.DataLoader(WaveformSet(df["path"], config), batch_size=batch_size,
                                         num_workers=workers, shuffle=False)
    start, row = time.time(), 0
    with torch.no_grad():
        for wavs in loader:
            feats = extractor(wavs).numpy()
            out[row:row + len(feats)] = feats.astype(np.float16)
            row += len(feats)
            if row % (batch_size * 20) < batch_size or row == len(df):
                rate = row / (time.time() - start)
                logging.info("%s/%s  %6d / %d  (%.0f clips/s, ~%.0f min left)", front_end, split,
                             row, len(df), rate, (len(df) - row) / rate / 60)
    out.flush()
    del out
    df[["utt_id", "label", "system_id", "speaker_id"]].to_csv(csv, index=False)
    done.write_text(f"{shape}\n")
    logging.info("wrote %s %s", npy, shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--front-end", default=None, help="lfcc or mfcc (default: model.front_end)")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "eval"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    front_end = args.front_end or config["model"]["front_end"]
    for split in args.splits:
        extract_split(split, front_end, config, args.batch_size, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
