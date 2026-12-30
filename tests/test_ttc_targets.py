from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_latent_ttc import compute_ttc_targets_for_batch, evaluate_test_split, ttc_safety_metrics


class TtcTargetTests(unittest.TestCase):
    def test_offset_one_targets_the_next_frame_and_its_mask(self):
        seq = 7  # 3 context frames + 4 windows
        mask = torch.tensor([[False, False, True, True, True, True, True]])
        batch = SimpleNamespace(end=torch.zeros(1, seq), mask_padding=mask,
                                info=[{"obs_ttc": torch.arange(seq).float()}])
        now, now_mask = compute_ttc_targets_for_batch(batch, num_cond=3, offset=0)
        nxt, nxt_mask = compute_ttc_targets_for_batch(batch, num_cond=3, offset=1)
        self.assertEqual(now[0, :, 0].tolist(), [2, 3, 4, 5])
        self.assertEqual(nxt[0, :, 0].tolist(), [3, 4, 5, 6])
        self.assertEqual(now_mask[0].tolist(), mask[0, 2:6].tolist())
        self.assertEqual(nxt_mask[0].tolist(), mask[0, 3:7].tolist())

    def test_safety_metrics_score_against_the_median_and_flag_late_warnings(self):
        target = torch.tensor([1.0, 2.0, 3.0, 21.0])
        constant = ttc_safety_metrics(torch.full_like(target, 2.5), target)  # median of 1, 2, 3, 21
        self.assertAlmostEqual(constant["ttc_median_baseline_mae"], (1.5 + 0.5 + 0.5 + 18.5) / 4)
        self.assertAlmostEqual(constant["ttc_skill"], 0.0)
        self.assertEqual(ttc_safety_metrics(target, target)["ttc_skill"], 1.0)
        late = ttc_safety_metrics(torch.tensor([1.05, 3.0, 2.0, 0.0]), target)  # near-term rows: 1, 2, 3
        self.assertAlmostEqual(late["near_term_fraction"], 0.75)
        self.assertAlmostEqual(late["near_term_overestimate_rate"], 1 / 3)  # 1.05 is within tolerance, 3.0 > 2.0 is not
        self.assertAlmostEqual(late["near_term_mean_overestimate"], (0.05 + 1.0 + 0.0) / 3, places=6)
        neg1 = ttc_safety_metrics(torch.tensor([1.0, 0.0]), torch.tensor([1.0, -1.0]))  # -1: no collision
        self.assertAlmostEqual(neg1["near_term_fraction"], 0.5)

    def test_collision_scores_agree_between_the_21_and_neg1_labels(self):
        pred = torch.tensor([1.5, 12.0, 0.0, -1.0])
        for none in (21.0, -1.0):
            scores = ttc_safety_metrics(pred, torch.tensor([1.0, 10.0, none, none]))
            self.assertAlmostEqual(scores["collision_fraction"], 0.5)
            self.assertAlmostEqual(scores["collision_mae"], 1.25)
            self.assertAlmostEqual(scores["near_term_mae"], 0.5)
            self.assertAlmostEqual(scores["no_collision_recall"], 0.5 if none < 0 else 0.0)
            self.assertEqual(scores["near_term_called_no_collision"], 0.0)

    def test_full_evaluation_scores_every_window_once(self):
        frames = torch.arange(10).float().view(10, 1, 1, 1).expand(10, 3, 2, 2)
        episode = SimpleNamespace(obs=frames, act=torch.zeros(10, dtype=torch.long),
                                  info={"obs_ttc": torch.arange(10).float() + 0.5})
        dataset = SimpleNamespace(num_episodes=2, load_episode=lambda i: episode)
        agent = SimpleNamespace(denoiser=SimpleNamespace(
            extract_latent=lambda obs, act: obs[:, -1].mean(dim=(1, 2, 3)).view(-1, 1, 1, 1)))

        class Head(torch.nn.Module):
            def forward(self, latents):
                assert not torch.is_grad_enabled(), "evaluation must run under no_grad or it keeps the graph (OOM on a real model)"
                return latents.flatten(1)[:, :1], None  # Predicts the last context frame's index.

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "ttc"
            summary = evaluate_test_split(agent, Head(), dataset, num_cond=4, offset=1, output=output,
                                          info={}, device=torch.device("cpu"), chunk=4)
            # Windows start at 0..5 (target frames 4..9 would need ttc[10]); the target is 1.5 above each prediction.
            self.assertEqual(summary["transitions"], 12)
            self.assertAlmostEqual(summary["ttc_mae"], 1.5, places=6)
            self.assertEqual(json.loads((output / "summary.json").read_text())["episodes"], 2)
            saved = np.load(output / "predictions.npz")
            self.assertEqual(saved["target_frame"].tolist(), [4, 5, 6, 7, 8, 9] * 2)
            self.assertEqual(saved["episode_id"].tolist(), [0] * 6 + [1] * 6)
            self.assertEqual((saved["target"] - saved["prediction"]).tolist(), [1.5] * 12)


if __name__ == "__main__":
    unittest.main()
