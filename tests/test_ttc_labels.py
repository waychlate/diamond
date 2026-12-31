from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_pixel_data import Dataset, check_neg1_labels, prepare

LABELS = [3.0, -1.0, 12.5, -1.0, 0.5]


def write_raw(root, column, labels):
    for split, ids in (("train", range(1, 9)), ("test", range(9, 11))):
        (root / split).mkdir(parents=True)
        for i in ids:
            n = len(labels)
            pd.DataFrame({"action": [1] * n, "reward": [0.0] * n, "done": [False] * n, "crashed": [0] * n,
                          column: labels}).to_csv(root / split / f"episode_{i:03d}_data.csv", index=False)
            np.savez(root / split / f"episode_{i:03d}_visuals.npz", visuals=np.zeros((n, 150, 600, 3), dtype=np.uint8))


class TtcLabelTests(unittest.TestCase):
    def converted(self, column, labels, check=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_raw(root / "raw", column, labels)
            prepare(root / "raw", root / "out", crop=False, ttc_column=column)
            if check:
                check_neg1_labels(root / "out")
            dataset = Dataset(root / "out/folds/fold_0/test")
            dataset.load_from_default_path()
            return dataset.load_episode(0).info["obs_ttc"].tolist()

    def test_no_collision_stays_minus_one_from_csv_to_the_training_label(self):
        self.assertEqual(self.converted("ttc_path", LABELS, check=True), LABELS[:-1])  # The final frame has no label

    def test_the_original_label_still_maps_missing_vehicles_to_five(self):
        self.assertEqual(self.converted("obs_ttc", LABELS), [3.0, 5.0, 12.5, 5.0])

    def test_the_check_refuses_data_without_minus_one(self):
        for wrong in (5.0, 21.0):
            with self.assertRaisesRegex(ValueError, "expected no collision to be -1"):
                self.converted("ttc_path", [3.0, wrong, 12.5, wrong, 0.5], check=True)

    def test_missing_values_in_the_new_labels_are_refused(self):
        with self.assertRaisesRegex(ValueError, "missing ttc_path"):
            self.converted("ttc_path", [3.0, float("nan"), 12.5, -1.0, 0.5])


if __name__ == "__main__":
    unittest.main()
