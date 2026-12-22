"""Package a trained run into one file under models/, safe to commit.

    python scripts/export_model.py                  # lfcc_resnext
    python scripts/export_model.py --run mfcc_resnext

Needs checkpoints/<run>/best.pt, features/<front_end>/stats.npz and
results/<run>/dev_results.json (from scripts/evaluate.py --split dev).
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse                                              # noqa: E402

import torch                                                 # noqa: E402

from src.inference import MODELS_DIR, Detector, _package_from_run  # noqa: E402
from src.utils import load_config                            # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--run", default="lfcc_resnext")
    args = parser.parse_args()

    pkg = _package_from_run(load_config(args.config), args.run)
    if pkg is None:
        sys.exit(f"checkpoints/{args.run}/best.pt not found - train the model first")

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"{args.run}.pt"
    torch.save(pkg, out)

    # Load it back the way a fresh clone would, to prove the file is complete.
    Detector(torch.load(out, weights_only=True))
    print(f"wrote {out.relative_to(MODELS_DIR.parent).as_posix()} "
          f"({out.stat().st_size / 1e6:.2f} MB, epoch {pkg['epoch']}, "
          f"dev EER {pkg['dev_eer_percent']:.3f}%, eval EER {pkg['eval_eer_percent']}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
