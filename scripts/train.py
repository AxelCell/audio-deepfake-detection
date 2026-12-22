"""Train the ResNeXt prototype on cached features and track dev EER.

    python scripts/train.py                      # settings from config.yaml
    python scripts/train.py --limit 2000 --epochs 1   # quick smoke test

Each epoch: one pass over train, then score the whole dev set and compute EER.
The best dev-EER model is kept in checkpoints/<run>/best.pt and every epoch is
logged to results/<run>/train_log.csv. Stops early after `patience` epochs
without improvement.
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse                                              # noqa: E402
import csv                                                   # noqa: E402
import json                                                  # noqa: E402
import logging                                               # noqa: E402
import time                                                  # noqa: E402
from pathlib import Path                                     # noqa: E402

import numpy as np                                           # noqa: E402
import torch                                                 # noqa: E402
from torch import nn                                         # noqa: E402

from src.dataset import feature_stats, load_split, make_batch   # noqa: E402
from src.metrics import compute_eer                          # noqa: E402
from src.model import bonafide_score, build_model, count_parameters   # noqa: E402
from src.utils import load_config, set_seed, setup_logging   # noqa: E402


@torch.no_grad()
def score(model, feats, mean, std, batch_size=256):
    model.eval()
    out = []
    for start in range(0, len(feats), batch_size):
        idx = np.arange(start, min(start + batch_size, len(feats)))
        out.append(bonafide_score(model(make_batch(feats, idx, mean, std))).numpy())
    return np.concatenate(out)


def split_eer(scores, labels):
    return compute_eer(scores[labels == 0], scores[labels == 1])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--run", default=None, help="run name (default: <front_end>_resnext)")
    parser.add_argument("--front-end", default=None, help="lfcc or mfcc (default: model.front_end)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="use only N train/dev clips (smoke test)")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    set_seed(config["seed"])
    torch.set_num_threads(os.cpu_count())
    if args.front_end:
        config["model"]["front_end"] = args.front_end
    tc, front_end = config["train"], config["model"]["front_end"]
    epochs = args.epochs or tc["epochs"]
    run = args.run or f"{front_end}_resnext"

    train_x, train_df = load_split(config, front_end, "train")
    dev_x, dev_df = load_split(config, front_end, "dev")
    # Statistics always come from the full train split, even in a smoke test.
    mean, std = feature_stats(config, front_end, train_x)
    if args.limit:
        rng = np.random.default_rng(config["seed"])
        keep_t = np.sort(rng.choice(len(train_x), args.limit, replace=False))
        keep_d = np.sort(rng.choice(len(dev_x), args.limit, replace=False))
        train_x, train_df = train_x[keep_t], train_df.iloc[keep_t].reset_index(drop=True)
        dev_x, dev_df = dev_x[keep_d], dev_df.iloc[keep_d].reset_index(drop=True)
    y_train = torch.tensor(train_df["label"].to_numpy())
    dev_labels = dev_df["label"].to_numpy()

    model = build_model(config)
    logging.info("model: ResNeXt, %d parameters; train %d clips, dev %d clips",
                 count_parameters(model), len(train_x), len(dev_x))

    # Weight each class by the inverse of its frequency, so the ~9x more
    # common fake class doesn't dominate the loss.
    weight = None
    if tc["class_weighted"]:
        counts = torch.bincount(y_train, minlength=2).float()
        weight = counts.sum() / (2 * counts)
        logging.info("class weights: real %.2f, fake %.2f", weight[0], weight[1])
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ckpt_dir = Path(config["paths"]["checkpoints"]) / run
    res_dir = Path(config["paths"]["results"]) / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    log_path = res_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "dev_eer_percent", "lr", "minutes"])

    rng = np.random.default_rng(config["seed"])
    best_eer, best_epoch, bs = float("inf"), 0, tc["batch_size"]
    for epoch in range(1, epochs + 1):
        model.train()
        start, losses = time.time(), []
        order = rng.permutation(len(train_x))
        n_batches = (len(order) + bs - 1) // bs
        for b in range(n_batches):
            idx = order[b * bs:(b + 1) * bs]
            logits = model(make_batch(train_x, idx, mean, std))
            loss = loss_fn(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if (b + 1) % 50 == 0:
                done = (b + 1) / n_batches
                logging.info("epoch %d  batch %d/%d  loss %.4f  (~%.1f min left in epoch)", epoch,
                             b + 1, n_batches, np.mean(losses[-50:]),
                             (time.time() - start) / done * (1 - done) / 60)
        sched.step()

        dev_eer = split_eer(score(model, dev_x, mean, std), dev_labels) * 100
        minutes = (time.time() - start) / 60
        lr = opt.param_groups[0]["lr"]
        logging.info("epoch %d done: train loss %.4f, dev EER %.3f%%, %.1f min",
                     epoch, np.mean(losses), dev_eer, minutes)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(float(np.mean(losses)), 5), round(dev_eer, 3),
                                    f"{lr:.2e}", round(minutes, 1)])

        state = {"model": model.state_dict(), "epoch": epoch, "dev_eer": dev_eer,
                 "config": config, "front_end": front_end}
        torch.save(state, ckpt_dir / "last.pt")
        if dev_eer < best_eer:
            best_eer, best_epoch = dev_eer, epoch
            torch.save(state, ckpt_dir / "best.pt")
            logging.info("  new best dev EER, saved %s", ckpt_dir / "best.pt")
        elif epoch - best_epoch >= tc["patience"]:
            logging.info("no improvement for %d epochs, stopping", tc["patience"])
            break

    summary = {"run": run, "front_end": front_end, "best_epoch": best_epoch,
               "best_dev_eer_percent": round(best_eer, 3), "parameters": count_parameters(model),
               "train_clips": len(train_x), "dev_clips": len(dev_x)}
    (res_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    logging.info("best dev EER %.3f%% at epoch %d", best_eer, best_epoch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
