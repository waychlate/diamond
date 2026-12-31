"""Compare the size-sweep and -1 label runs scored by slurm/eval_models.sh. Needs only numpy, no GPU.

Pixels are on KineMamba's [-0.5, 0.5] scale. Differences are against the 55M ttc_path run, paired by episode, with a
95% bootstrap interval over episodes. It covers the choice of test episodes, not the training seed (one per run).
Prints Markdown and writes it to <root>/model_comparison.md:
  python scripts/compare_models.py --root /blue/iruchkin/khek.do/diamond_pixel_results
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

BASE = "cv_kinemamba_unet_ttc_pw05_gain40_path"
RUNS = {"55M": BASE, "75M": BASE + "_d1664", "130M": BASE + "_d3392", "170M": BASE + "_d4672",
        "400M": BASE + "_d11904", "55M, -1 label": BASE + "_neg1"}
# Two separate questions, each against the 55M ttc_path run: model size, and how "no collision" is labelled.
COMPARISONS = {"Model size (55M to 400M, ttc_path label)": ["55M", "75M", "130M", "170M", "400M"],
               "No-collision label: 21 against -1 (both 55M)": ["55M", "55M, -1 label"]}


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def pixel_sums(run):
    """{metric: (episode ids, error sums, weight sums)} of the one-step evaluation, on KineMamba's scale."""
    path = run / "pixel_eval_best/episodes.csv"
    if not (run / "pixel_eval_best/summary.json").is_file():
        return {}
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    column = lambda name: np.array([float(r[name]) for r in rows])
    ids = np.array([int(r["episode_id"]) for r in rows])
    return {"unmasked": (ids, column("absolute_error") / 2, column("pixel_channels")),
            "masked": (ids, column("masked_absolute_error") / 2, column("mask_weight_channels"))}


def ttc_rows(run):
    path = run / "ttc_eval_best_rows/predictions.npz"
    if not (run / "ttc_eval_best_rows/summary.json").is_file():
        return None
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files}


def ttc_sums(rows):
    """Collision rows only (0 <= target <= 20), which are the same rows under the 21 and -1 labels."""
    error, target = np.abs(rows["prediction"] - rows["target"]), rows["target"]
    ids, index = np.unique(rows["episode_id"], return_inverse=True)
    per_episode = lambda keep, value: np.bincount(index, weights=value * keep, minlength=len(ids))
    result = {}
    for name, keep in (("collision", (target >= 0) & (target <= 20)), ("near", (target >= 0) & (target < 5))):
        result[name] = (ids, per_episode(keep, error), per_episode(keep, np.ones_like(error)))
    return result


def check_same_rows(name, rows, base):
    """The runs must be scored on the same frames with the same TTC, up to how "no collision" is written."""
    plain = lambda r: np.where((r["target"] < 0) | (r["target"] > 20), 21, r["target"])
    for key in ("episode_id", "target_frame"):
        if not np.array_equal(rows[key], base[key]):
            raise ValueError(f"{name} was not scored on the same frames as the 55M run")
    if not np.allclose(plain(rows), plain(base), atol=1e-3):
        raise ValueError(f"{name}'s TTC targets differ from the 55M run's beyond the no-collision value")


def paired_difference(run, base, draws=10000, seed=0):
    """(difference of pooled MAEs, low, high), resampling whole episodes. The same episodes are drawn for both."""
    (ids, e, w), (base_ids, be, bw) = run, base
    if not np.array_equal(ids, base_ids) or not np.allclose(w, bw):
        raise ValueError("Runs were not scored on the same episodes")
    counts = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
    counts = counts[counts @ w > 0]  # A draw with nothing to score has no MAE (only possible with very few episodes)
    samples = counts @ e / (counts @ w) - counts @ be / (counts @ bw)
    return (e.sum() / w.sum() - be.sum() / bw.sum(), *np.percentile(samples, [2.5, 97.5]))


def table(header, rows):
    return "\n".join(["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]])


def number(value, digits):
    return "-" if value is None else f"{value:.{digits}f}"


def compare(root):
    return "\n".join(["# DIAMOND model comparison, fold 0, best.pt\n",
                      "Pixel MAE on KineMamba's [-0.5, 0.5] scale, TTC in seconds, lower is better unless noted. best.pt was "
                      "chosen on these same validation episodes. One training seed per run. `-` = not scored yet.\n",
                      *(section(Path(root), title, names) for title, names in COMPARISONS.items())])


def section(root, title, names):
    loaded = {}
    for name in names:
        run = root / RUNS[name] / "fold_0"
        rows = ttc_rows(run)
        loaded[name] = {"best": read_json(run / "checkpoints/best.json") or {}, "cost": read_json(run / "model_cost_best.json") or {},
                        "pixels": read_json(run / "pixel_eval_best/summary.json") or {},
                        "ttc": read_json(run / "ttc_eval_best_rows/summary.json") or {},
                        "rollout": (read_json(run / "rollout_best_h20_rows/summary.json") or {}).get("overall", {}),
                        "rows": rows, "sums": {**pixel_sums(run), **(ttc_sums(rows) if rows else {})}}
    base = loaded["55M"]
    accuracy, ttc, cost, differences = [], [], [], []
    for name, r in loaded.items():
        if r["rows"] and base["rows"]:
            check_same_rows(name, r["rows"], base["rows"])
        p, t, o, c = r["pixels"], r["ttc"], r["rollout"], r["cost"]
        accuracy.append([name, str(r["best"].get("epoch", "-")),
                         number(p.get("unmasked_mae_kinemamba_scale"), 5), number(p.get("masked_mae_kinemamba_scale"), 5),
                         number(o.get("unmasked_mae_kinemamba_scale"), 5), number(o.get("masked_mae_kinemamba_scale"), 5)])
        ttc.append([name] + [number(t.get(k), 3) for k in ("collision_mae", "near_term_mae", "near_term_overestimate_rate",
                    "near_term_called_no_collision", "no_collision_recall")]
                   + [number(o.get("ttc_collision_mae"), 3), number(t.get("ttc_mae"), 3)])
        params = (c["next_frame_params"] + c["ttc_head_params"]) / 1e6 if c else None
        cost.append([name, number(params, 2), number(c.get("latency_ms_median"), 1), number(c.get("latency_ms_p95"), 1),
                     number(c.get("peak_memory_mb"), 0), c.get("device", "-")])
        if name != "55M":
            cells = [name]
            for key, digits in (("unmasked", 5), ("masked", 5), ("collision", 3), ("near", 3)):
                if key in r["sums"] and key in base["sums"]:
                    d, low, high = paired_difference(r["sums"][key], base["sums"][key])
                    cells.append(f"{d:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
                else:
                    cells.append("-")
            differences.append(cells)
    return "\n\n".join([
        f"## {title}",
        "### Pixel MAE",
        table(["Model", "Best epoch", "One-step unmasked", "One-step masked", "Rollout unmasked", "Rollout masked"], accuracy),
        "### TTC",
        table(["Model", "Collision-row MAE", "Near-term MAE (< 5 s)", "Near-term overestimate rate",
               "Near-term called no collision", "No-collision recall (higher is better)", "Rollout collision-row MAE",
               "All-row MAE (not comparable with the -1 label)"], ttc),
        "### Difference from 55M (negative = better), 95% interval over episodes",
        table(["Model", "One-step unmasked", "One-step masked", "Collision-row TTC MAE", "Near-term TTC MAE"], differences),
        "### Cost of one predicted frame (3 Euler passes, batch 1, pixels only)",
        table(["Model", "Parameters with TTC head (M)", "Median latency (ms)", "p95 latency (ms)", "Peak memory (MB)", "GPU"], cost),
    ]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Folder holding the runs")
    args = parser.parse_args()
    text = compare(args.root)
    print(text)
    (args.root / "model_comparison.md").write_text(text)
