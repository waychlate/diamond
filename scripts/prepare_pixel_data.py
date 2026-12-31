"""Convert raw episodes once and make five disjoint, symlink-backed CV datasets.

Folds follow KineMamba's src/make_cv_folds.py: train and test episodes pooled in sorted
file order, split with sklearn KFold(5, shuffle=True, random_state=seed). The same
assignment is written to cv_folds.json in KineMamba's format so both models can read it.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import Dataset
from convert_and_process import convert_data


def source_manifest(source):
    manifest = {}
    for split in ("train", "test"):
        csvs = sorted((source / split).glob("episode_*_data.csv"))
        if not csvs:
            raise ValueError(f"No episode CSV files in {source / split}")
        visuals = sorted(p.name.removesuffix("_visuals.npz") for p in (source / split).glob("*_visuals.npz"))
        if visuals != [p.name.removesuffix("_data.csv") for p in csvs]:
            # KineMamba lists episodes by their visuals files; the two listings must agree.
            raise ValueError(f"Episode CSV and visuals files differ in {source / split}")
        records = []
        for csv in csvs:
            images = csv.with_name(csv.name.replace("_data.csv", "_visuals.npz"))
            for path in (csv, images):
                stat = path.stat()  # Missing pairs must fail rather than silently disappear.
                records.append((path.name, stat.st_size, stat.st_mtime_ns))
        manifest[split] = {"episodes": [p.stem.removesuffix("_data") for p in csvs],
                           "fingerprint": hashlib.sha256(json.dumps(records).encode()).hexdigest()}
    return manifest


def kfold(n, n_folds=5, seed=0):
    """Validation indices of sklearn KFold(n_folds, shuffle=True, random_state=seed), without sklearn."""
    order = np.arange(n)
    np.random.RandomState(seed).shuffle(order)
    sizes = np.full(n_folds, n // n_folds)
    sizes[: n % n_folds] += 1
    return [np.sort(order[stop - size:stop]) for size, stop in zip(sizes, np.cumsum(sizes))]


def make_subset(episodes, destination):
    """episodes: (converted dataset, episode id) pairs, possibly from both splits."""
    subset = Dataset(destination, save_on_disk=False)
    # Metadata comes from these episodes only; links reference the one converted copy.
    for source, original_id in episodes:
        episode = source.load_episode(int(original_id))
        new_id = subset.add_episode(episode)
        link = subset._get_episode_path(new_id)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(source._get_episode_path(int(original_id)).resolve())
    subset.save_to_default_path()


def prepare(source, output, seed=0, crop=True, ttc_column="obs_ttc"):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 2, "source": str(source), "seed": seed,
                "raw": source_manifest(source)}
    if not crop:
        manifest["crop"] = False  # Absent for cropped data, so older prepared directories stay valid.
    if ttc_column != "obs_ttc":
        manifest["ttc_column"] = ttc_column  # Absent for the default, for the same reason.
    # An array job and the meeting evaluation can safely request the same preparation.
    with output.with_name(output.name + ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = output / "manifest.json"
        if output.exists():
            if not ready.exists() or json.loads(ready.read_text()) != manifest:
                raise ValueError(f"{output} is incomplete or belongs to different data/seed; choose a new output directory")
            return output
        with tempfile.TemporaryDirectory(prefix=output.name + ".", dir=output.parent) as tmp:
            stage = Path(tmp) / "data"
            convert_data(source, stage, crop=crop, ttc_column=ttc_column)
            datasets = {}
            for split in ("train", "test"):
                ds = Dataset(stage / split)
                ds.load_from_default_path()
                if ds.num_episodes != len(manifest["raw"][split]["episodes"]):
                    raise ValueError(f"Conversion skipped episodes in {split}; preparation aborted")
                datasets[split] = ds
            # Pooled order matches KineMamba: train episodes, then test, each sorted by name.
            pooled = [(split, local_id) for split in ("train", "test")
                      for local_id in range(datasets[split].num_episodes)]
            names = [f"{split}/{manifest['raw'][split]['episodes'][i]}_visuals.npz" for split, i in pooled]
            if len(pooled) < 5:
                raise ValueError("Five-fold CV requires at least five episodes")
            folds = []
            for fold, val_ids in enumerate(kfold(len(pooled), 5, seed)):
                train_ids = np.setdiff1d(np.arange(len(pooled)), val_ids)
                folds.append({"train": [names[i] for i in train_ids], "val": [names[i] for i in val_ids]})
                fold_dir = stage / "folds" / f"fold_{fold}"
                make_subset([(datasets[pooled[i][0]], pooled[i][1]) for i in train_ids], fold_dir / "train")
                make_subset([(datasets[pooled[i][0]], pooled[i][1]) for i in val_ids], fold_dir / "test")
                (fold_dir / "split.json").write_text(json.dumps({
                    "fold": fold, "seed": seed, "train_ids": train_ids.tolist(),
                    "validation_ids": val_ids.tolist(),
                    "train_episodes": folds[-1]["train"], "validation_episodes": folds[-1]["val"],
                    "note": "fold test/ is validation; ids index the pooled train+test episode list",
                }, indent=2) + "\n")
            (stage / "cv_folds.json").write_text(json.dumps({
                "seed": seed, "n_folds": 5, "data_dir": str(source),
                "n_episodes": len(pooled), "folds": folds}, indent=2) + "\n")
            # Relative links: they survive the rename out of staging and any later move of the whole directory.
            for link in (stage / "folds").rglob("*.pt"):
                if link.is_symlink():
                    target = os.path.relpath(link.resolve(), link.parent)
                    link.unlink()
                    link.symlink_to(target)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            stage.rename(output)
    return output


def check_neg1_labels(prepared):
    """Stop unless "no collision" is stored as -1 and nothing sits above 20 s. Also catches prepared data being reused
    from before convert_and_process.py kept negative labels (it stored them as 5.0)."""
    negative = above = total = 0
    for fold in ("train", "test"):
        dataset = Dataset(Path(prepared) / "folds/fold_0" / fold)
        dataset.load_from_default_path()
        for i in range(dataset.num_episodes):
            # Read the label only; Episode.load would also unpack every frame.
            ttc = torch.load(dataset._get_episode_path(i), map_location="cpu", weights_only=False)["info"]["obs_ttc"]
            negative, above, total = negative + int((ttc == -1).sum()), above + int((ttc > 20).sum()), total + len(ttc)
    if negative == 0 or above > 0:
        raise ValueError(f"{prepared}: expected no collision to be -1, found {negative} labels at -1 and {above} above "
                         f"20 s out of {total}. Move this directory aside and prepare it again.")
    print(f"Label check passed: {negative:,} of {total:,} TTC labels are -1 (no collision), none above 20 s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-crop", action="store_true",
                        help="Resize the whole frame like KineMamba instead of cropping rows 60-150 first")
    parser.add_argument("--ttc-column", default="obs_ttc",
                        help="CSV column used as the TTC label: obs_ttc (lane-binned), ttc_exact or ttc_path")
    parser.add_argument("--check-neg1", action="store_true",
                        help="Stop unless no collision is stored as -1 (the _neg1 datasets)")
    args = parser.parse_args()
    print(prepare(args.source, args.output, args.seed, crop=not args.no_crop, ttc_column=args.ttc_column))
    if args.check_neg1:
        check_neg1_labels(args.output)
