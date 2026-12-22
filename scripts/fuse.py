"""Score-level fusion of several trained models (Tahaoglu et al., 2025).

    python scripts/fuse.py --runs lfcc_resnext mfcc_resnext

Needs results/<run>/dev_scores.csv and eval_scores.csv for every run (from
scripts/evaluate.py --split dev / eval). A small MLP learns to combine the
scores on DEV, then is applied once to EVAL - the eval set never influences
the fusion. Also reports a plain average of standardised scores as a check
that the MLP is earning its place.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse                                              # noqa: E402
import json                                                  # noqa: E402
from pathlib import Path                                     # noqa: E402

import numpy as np                                           # noqa: E402
import pandas as pd                                          # noqa: E402
from sklearn.neural_network import MLPClassifier             # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402

from src.metrics import compute_eer                          # noqa: E402
from src.utils import load_config                            # noqa: E402


def load_scores(res_root, runs, split):
    merged = None
    for run in runs:
        df = pd.read_csv(res_root / run / f"{split}_scores.csv", dtype={"system_id": str})
        df = df[["utt_id", "label", "system_id", "score"]].rename(columns={"score": run})
        merged = df if merged is None else merged.merge(df[["utt_id", run]], on="utt_id")
    return merged


def eer_of(df, col):
    return compute_eer(df.loc[df.label == 0, col], df.loc[df.label == 1, col])[0] * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    res_root = Path(config["paths"]["results"])
    dev, ev = load_scores(res_root, args.runs, "dev"), load_scores(res_root, args.runs, "eval")

    scaler = StandardScaler().fit(dev[args.runs])
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=1000, random_state=config["seed"])
    mlp.fit(scaler.transform(dev[args.runs]), dev["label"])
    # Column 0 is P(real), so higher = more likely bona fide, as everywhere else.
    ev["fused_mlp"] = mlp.predict_proba(scaler.transform(ev[args.runs]))[:, 0]
    ev["fused_mean"] = scaler.transform(ev[args.runs]).mean(axis=1)

    rows = {run: round(eer_of(ev, run), 3) for run in args.runs}
    rows["fusion (mean)"] = round(eer_of(ev, "fused_mean"), 3)
    rows["fusion (MLP)"] = round(eer_of(ev, "fused_mlp"), 3)
    bona = ev.loc[ev.label == 0, "fused_mlp"]
    per_attack = {a: round(compute_eer(bona, g["fused_mlp"])[0] * 100, 3)
                  for a, g in ev[ev.label == 1].groupby("system_id")}

    out_dir = res_root / ("fusion_" + "+".join(args.runs))
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out_dir / "eval_scores.csv", index=False)
    (out_dir / "eval_results.json").write_text(json.dumps(
        {"runs": args.runs, "eval_eer_percent": rows, "fused_mlp_per_attack_eer_percent": per_attack},
        indent=2))

    print("\nEER on eval (71,237 clips, lower is better):")
    for name, eer in rows.items():
        print(f"  {name:<22} {eer:7.3f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
