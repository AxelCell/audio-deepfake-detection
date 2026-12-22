"""Draw the per-attack eval EER chart used in the README.

    python scripts/plot_results.py

Reads results/<run>/eval_results.json for the LFCC and MFCC runs and writes
figures/eval_eer_per_attack.png.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import json                                                  # noqa: E402
from pathlib import Path                                     # noqa: E402

import matplotlib                                            # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402

from src.utils import load_config                            # noqa: E402

RUNS = [("lfcc_resnext", "LFCC", "#257de0"), ("mfcc_resnext", "MFCC", "#f47230")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    config = load_config()
    results = {run: json.loads((Path(config["paths"]["results"]) / run / "eval_results.json").read_text())
               for run, _, _ in RUNS}
    attacks = sorted(results[RUNS[0][0]]["per_attack_eer_percent"])
    rows = ["All (pooled)"] + attacks

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(8, 6.2), dpi=150)
    y = np.arange(len(rows))[::-1]
    height = 0.38
    for i, (run, name, colour) in enumerate(RUNS):
        r = results[run]
        values = [r["eer_percent"]] + [r["per_attack_eer_percent"][a] for a in attacks]
        offset = (0.5 - i) * height
        ax.barh(y + offset, values, height=height - 0.04, color=colour, label=f"{name}  ({r['eer_percent']:.2f}% pooled)")
        # Label only the rows people will ask about: the headline and the worst attacks.
        for row, v in zip(rows, values):
            if row in ("All (pooled)", "A17", "A18"):
                ax.text(v + 0.4, y[rows.index(row)] + offset, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)

    ax.axvline(8.09, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(8.09 + 0.3, y[0] + 0.75, "official LFCC-GMM baseline, 8.09%", fontsize=8, color=MUTED)

    ax.set_yticks(y, rows)
    ax.set_xlabel("Equal error rate on the eval set, % (lower is better)")
    ax.set_xlim(0, max(results[RUNS[1][0]]["per_attack_eer_percent"].values()) * 1.15)
    ax.set_ylim(y[-1] - 0.7, y[0] + 1.2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.8), frameon=False)
    lfcc, mfcc = (results[run]["per_attack_eer_percent"] for run, _, _ in RUNS)
    wins = sum(lfcc[a] < mfcc[a] for a in attacks)
    ax.set_title(f"Unseen attacks A07–A19: LFCC is better on {wins} of {len(attacks)}",
                 loc="left", fontsize=12, color=TEXT)

    out = Path(config["paths"]["figures"]) / "eval_eer_per_attack.png"
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
