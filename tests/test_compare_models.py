import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import RUNS, compare, paired_difference


def write_run(root, name, error, none=21.0, shift=0.0):
    run = root / RUNS[name] / "fold_0"
    for folder in ("pixel_eval_best", "ttc_eval_best_rows"):
        (run / folder).mkdir(parents=True)
    (run / "pixel_eval_best/summary.json").write_text(json.dumps({"unmasked_mae_kinemamba_scale": error / 2}))
    (run / "ttc_eval_best_rows/summary.json").write_text(json.dumps({"collision_mae": error}))
    with (run / "pixel_eval_best/episodes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode_id", "absolute_error", "pixel_channels", "masked_absolute_error", "mask_weight_channels"])
        writer.writerows([[i, error * 10, 10, error * 2, 2] for i in range(4)])
    target = np.array([1.0, 10.0, none, 2.0]) + np.array([shift, 0, 0, 0])
    np.savez(run / "ttc_eval_best_rows/predictions.npz", episode_id=np.arange(4), target_frame=np.full(4, 20),
             prediction=target + error, target=target)


class CompareModelsTests(unittest.TestCase):
    def test_labels_compare_on_collision_rows_and_missing_runs_are_blank(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "55M", 0.5)
            write_run(root, "55M, -1 label", 0.25, none=-1.0)
            text = compare(root)
            self.assertIn("| 55M, -1 label | -0.12500 [-0.12500, -0.12500] | -0.12500 [-0.12500, -0.12500] | "
                          "-0.250 [-0.250, -0.250] | -0.250 [-0.250, -0.250] |", text)
            self.assertIn("| 400M | - | - | - | - |", text)
            sizes, labels = text.split("\n## ")[1:]  # The -1 run is its own comparison, not part of the size sweep
            self.assertNotIn("| 55M, -1 label |", sizes)
            self.assertNotIn("| 400M |", labels)

    def test_different_targets_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            write_run(Path(temporary), "55M", 0.5)
            write_run(Path(temporary), "75M", 0.5, shift=0.5)
            with self.assertRaisesRegex(ValueError, "TTC targets differ"):
                compare(temporary)

    def test_difference_pools_before_dividing(self):
        ids = np.arange(2)
        base = (ids, np.array([1.0, 1.0]), np.array([1.0, 3.0]))
        run = (ids, np.array([3.0, 1.0]), np.array([1.0, 3.0]))
        self.assertAlmostEqual(paired_difference(run, base)[0], 0.5)


if __name__ == "__main__":
    unittest.main()
