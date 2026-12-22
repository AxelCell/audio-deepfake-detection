"""Score the eval set with the best checkpoint and report EER.

    python scripts/evaluate.py                     # run named <front_end>_resnext
    python scripts/evaluate.py --run lfcc_resnext --split dev

Writes results/<run>/<split>_scores.csv (one score per clip, higher = more
likely real) and results/<run>/<split>_results.json with the overall EER and
the EER for each attack against all bona fide clips.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse                                              # noqa: E402
import json                                                  # noqa: E402
import logging                                               # noqa: E402
from pathlib import Path                                     # noqa: E402

import torch                                                 # noqa: E402

from src.dataset import feature_stats, load_split            # noqa: E402
from src.metrics import compute_eer                          # noqa: E402
from src.model import build_model                            # noqa: E402
from src.utils import load_config, setup_logging             # noqa: E402

from scripts.train import score                              # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--run", default=None)
    parser.add_argument("--split", default="eval", choices=["dev", "eval"])
    args = parser.parse_args()

    setup_logging()
    torch.set_num_threads(os.cpu_count())
    config = load_config(args.config)
    run = args.run or f"{config['model']['front_end']}_resnext"
    ckpt = torch.load(Path(config["paths"]["checkpoints"]) / run / "best.pt", weights_only=False)
    front_end = ckpt["front_end"]

    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    train_x, _ = load_split(config, front_end, "train", in_memory=False)
    mean, std = feature_stats(config, front_end, train_x)
    feats, df = load_split(config, front_end, args.split, in_memory=False)
    logging.info("scoring %d %s clips with %s (epoch %d, dev EER %.3f%%)",
                 len(df), args.split, run, ckpt["epoch"], ckpt["dev_eer"])

    df["score"] = score(model, feats, mean, std)
    res_dir = Path(config["paths"]["results"]) / run
    res_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(res_dir / f"{args.split}_scores.csv", index=False)

    bona = df.loc[df["label"] == 0, "score"].to_numpy()
    eer, threshold = compute_eer(bona, df.loc[df["label"] == 1, "score"].to_numpy())
    per_attack = {}
    for attack, group in df[df["label"] == 1].groupby("system_id"):
        per_attack[attack] = round(compute_eer(bona, group["score"].to_numpy())[0] * 100, 3)

    results = {"run": run, "split": args.split, "clips": len(df), "eer_percent": round(eer * 100, 3),
               "threshold": round(threshold, 4), "per_attack_eer_percent": per_attack,
               "checkpoint_epoch": ckpt["epoch"], "checkpoint_dev_eer_percent": round(ckpt["dev_eer"], 3)}
    (res_dir / f"{args.split}_results.json").write_text(json.dumps(results, indent=2))

    print(f"\n{run} on {args.split}: EER = {eer * 100:.3f}%  ({len(df):,} clips)")
    print("per attack: " + "  ".join(f"{a} {e:.2f}%" for a, e in per_attack.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
