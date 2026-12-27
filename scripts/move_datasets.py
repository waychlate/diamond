"""One-off: move the raw and prepared datasets in /blue/iruchkin/khek.do into data/, keeping them usable.

Plain `mv` would break them: the _split folders and the prepared *_kfold* folders hold absolute symlinks, and each
prepared folder's manifest.json names its source by absolute path (prepare_pixel_data.py refuses a mismatch).
This moves every dataset_* / diamond_dataset_* entry, rewrites every symlink inside data/ that pointed at a moved
entry as a relative link to its new place, updates the manifests, and deletes the stale *.lock files.

Dry run by default; nothing changes until --apply. Run on a login node while no job uses the datasets:
    python scripts/move_datasets.py            # report
    python scripts/move_datasets.py --apply    # move
"""
import argparse
import json
import os
from pathlib import Path


def plan(base):
    moved = sorted(p for p in base.iterdir() if p.name.startswith(("dataset_", "diamond_dataset_")) and p.suffix != ".lock")
    locks = sorted(base.glob("*.lock"))
    return moved, locks


def retarget(target, base, data, names):
    """New absolute target for a link into a moved entry, else None."""
    parts = Path(target).relative_to(base).parts if Path(target).is_relative_to(base) else ()
    return data.joinpath(*parts) if parts and parts[0] in names else None


def move(base, apply):
    data = base / "data"
    moved, locks = plan(base)
    names = {p.name for p in moved}
    clashes = [p.name for p in moved if (data / p.name).exists()]
    if clashes:
        raise SystemExit(f"Already in {data}: {clashes}")
    for p in moved:
        print(f"move   {p.name} -> data/{p.name}")
    for p in locks:
        print(f"delete {p.name}")
    if not apply:
        print(f"Dry run: {len(moved)} to move, {len(locks)} lock files. Rerun with --apply.")
        return
    data.mkdir(exist_ok=True)
    for p in moved:
        p.rename(data / p.name)  # Same filesystem: an instant rename, no copying.
    for p in locks:
        p.unlink()
    fixed = broken = 0
    for root, dirs, files in os.walk(data):
        for name in dirs + files:
            link = Path(root) / name
            if not link.is_symlink():
                continue
            target = os.readlink(link)
            new = retarget(target, base, data, names) if os.path.isabs(target) else None
            if new is not None:
                link.unlink()
                link.symlink_to(os.path.relpath(new, link.parent))
                fixed += 1
            if not link.exists():
                broken += 1
                if broken <= 5:
                    print(f"broken link: {link} -> {os.readlink(link)}")
    for manifest in data.glob("*/manifest.json"):
        record = json.loads(manifest.read_text())
        new = retarget(record.get("source", ""), base, data, names)
        if new is not None:
            record["source"] = str(new)
            manifest.write_text(json.dumps(record, indent=2) + "\n")
            print(f"manifest source -> {new}  ({manifest.parent.name})")
    for folds in data.glob("*/cv_folds.json"):
        record = json.loads(folds.read_text())
        new = retarget(record.get("data_dir", ""), base, data, names)
        if new is not None:
            record["data_dir"] = str(new)
            folds.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Done: {len(moved)} moved, {fixed} links made relative, {broken} broken links.")


def _self_check():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        base = Path(t)
        (base / "dataset_raw").mkdir(); (base / "dataset_raw" / "ep.npz").write_text("x")
        (base / "dataset_raw_split" / "train").mkdir(parents=True)
        (base / "dataset_raw_split" / "train" / "ep.npz").symlink_to(base / "dataset_raw" / "ep.npz")
        prep = base / "diamond_dataset_x"; (prep / "folds").mkdir(parents=True); (prep / "ep.pt").write_text("y")
        (prep / "folds" / "ep.pt").symlink_to(prep / "ep.pt")
        (prep / "manifest.json").write_text(json.dumps({"source": str(base / "dataset_raw_split")}))
        (base / "diamond_dataset_x.lock").write_text("")
        (base / "venvs").mkdir()
        move(base, apply=True)
        data = base / "data"
        assert (data / "dataset_raw_split" / "train" / "ep.npz").read_text() == "x"
        assert not os.path.isabs(os.readlink(data / "dataset_raw_split" / "train" / "ep.npz"))
        assert (data / "diamond_dataset_x" / "folds" / "ep.pt").read_text() == "y"
        assert json.loads((data / "diamond_dataset_x" / "manifest.json").read_text())["source"] == str(data / "dataset_raw_split")
        assert (base / "venvs").is_dir() and not (base / "diamond_dataset_x.lock").exists()
    print("self-check ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("/blue/iruchkin/khek.do"))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    _self_check() if args.self_check else move(args.base, args.apply)
