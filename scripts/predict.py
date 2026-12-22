"""Say whether audio clips are real or fake, using a trained model.

    python scripts/predict.py path\to\clip.flac [more files ...]
    python scripts/predict.py --demo              # 4 real + 4 fake eval clips, with the true answer
    python scripts/predict.py --demo --run mfcc_resnext

Works on a fresh clone with the packaged model in models/. --demo needs the
dataset. The decision threshold comes from the DEV set (the EER point), never
from eval.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse                                              # noqa: E402
from pathlib import Path                                     # noqa: E402

import numpy as np                                           # noqa: E402

from src.inference import Detector                           # noqa: E402
from src.protocol import load_protocol                       # noqa: E402
from src.utils import load_config                            # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--run", default="lfcc_resnext")
    parser.add_argument("--demo", action="store_true", help="pick 4 real + 4 fake clips from eval")
    args = parser.parse_args()

    config = load_config(args.config)
    detector = Detector.load(config, args.run)

    truth = {}
    files = list(args.files)
    if args.demo:
        df = load_protocol("eval", config)
        rng = np.random.default_rng(config["seed"])
        for label in (0, 1):
            pick = df[df.label == label].iloc[rng.choice((df.label == label).sum(), 4, replace=False)]
            for _, r in pick.iterrows():
                files.append(r.path)
                truth[r.path] = ("REAL" if label == 0 else f"FAKE ({r.system_id})")
    if not files:
        parser.error("give audio files, or use --demo")

    print(f"\nModel: {args.run} (epoch {detector.info['epoch']}, from {detector.source}), "
          f"threshold {detector.threshold:.3f} (from dev set)\n")
    print(f"{'file':<20} {'P(real)':>8}   {'prediction':<11} {'true answer' if truth else ''}")
    correct = 0
    for path in files:
        _, p_real, pred = detector.score(path)
        line = f"{Path(path).stem:<20} {p_real:8.3f}   {pred:<11}"
        if path in truth:
            ok = truth[path].startswith(pred)
            correct += ok
            line += f" {truth[path]:<12} {'correct' if ok else 'WRONG'}"
        print(line)
    if truth:
        print(f"\n{correct} / {len(truth)} correct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
