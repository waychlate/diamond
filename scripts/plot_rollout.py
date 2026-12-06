"""Plots for one rollout evaluation (scripts/evaluate_rollout.py output, copied locally):

- rollout_unmasked_mae.png / rollout_masked_mae.png: MAE at each rollout step, pooled over episodes, with the
  middle 50% of episodes shaded. Pixels on KineMamba's [-0.5, 0.5] scale.
- rollout_frames.png: the median-error episode, ground truth above prediction, at a few rollout steps.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2457A6"


def episode_quartiles(rows, metric, horizon):
    """(25th, 75th percentile) of per-episode MAE at each step, on KineMamba's scale."""
    by_step = [[] for _ in range(horizon)]
    for row in rows:
        if row[metric] not in ("", None):  # Masked MAE is empty when a target has no vehicle pixels
            by_step[int(row["step"]) - 1].append(float(row[metric]) / 2)
    return np.array([np.percentile(v, (25, 75)) for v in by_step]).T


def mae_figure(summary, rows, metric, title, path):
    steps = [s["step"] for s in summary["per_step"]]
    pooled = [s[f"{metric}_kinemamba_scale"] for s in summary["per_step"]]
    low, high = episode_quartiles(rows, metric, len(steps))
    fig, ax = plt.subplots(figsize=(6.4, 4), dpi=200)
    ax.fill_between(steps, low, high, color=BLUE, alpha=0.18, linewidth=0, label="middle 50% of episodes")
    ax.plot(steps, pooled, color=BLUE, marker="o", markersize=3, label="all episodes (pooled)")
    ax.set_xlabel("Rollout step (frames predicted ahead)")
    ax.set_ylabel("MAE (pixels in [-0.5, 0.5])")
    ax.set_title(title)
    ax.set_xticks([1, 5, 10, 15, 20] if len(steps) == 20 else steps)
    ax.set_xlim(1, len(steps))
    ax.set_ylim(0, 1.15 * max(max(pooled), high.max()))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def frames_figure(npz, show_steps, path):
    targets, predictions = npz["targets"], npz["predictions"]
    show_steps = [s for s in show_steps if s <= len(targets)]
    fig, axes = plt.subplots(2, len(show_steps), figsize=(3.2 * len(show_steps), 1.6), dpi=200, squeeze=False)
    for col, step in enumerate(show_steps):
        for row, (frames, name) in enumerate(((targets, "Ground truth"), (predictions, "Prediction"))):
            ax = axes[row, col]
            ax.imshow(frames[step - 1])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Step {step}", fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center")
    fig.suptitle(f"Median-error episode ({int(npz['episode_id'])}), 20 real context frames then rollout", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(args):
    rollout = args.rollout_dir
    summary = json.loads((rollout / "summary.json").read_text())
    with (rollout / "episode_steps.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    out = args.output or rollout / "plots"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.label}, " if args.label else ""
    n = summary["episodes"]
    mae_figure(summary, rows, "unmasked_mae", f"{name}unmasked (whole-frame) pixel MAE over the rollout ({n} episodes)",
               out / "rollout_unmasked_mae.png")
    mae_figure(summary, rows, "masked_mae", f"{name}masked (vehicle) pixel MAE over the rollout ({n} episodes)",
               out / "rollout_masked_mae.png")
    frames_figure(np.load(rollout / "median_episode.npz"), args.steps, out / "rollout_frames.png")
    print(f"Wrote 3 figures to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollout_dir", type=Path, help="A rollout output directory, e.g. viz/<run>/fold_0/rollout_best_h20")
    parser.add_argument("--output", type=Path, help="Default: <rollout_dir>/plots")
    parser.add_argument("--label", default="", help="Prefix for the plot titles, e.g. 'DIAMOND'")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 5, 10, 20], help="Rollout steps in the frames figure")
    main(parser.parse_args())
