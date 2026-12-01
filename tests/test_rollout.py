from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_rollout import episode_window, median_episode, rollout
from data import Episode


class RolloutTests(unittest.TestCase):
    def test_predictions_are_fed_back_and_actions_follow_the_target_frame(self):
        frames = torch.arange(7).view(1, 7, 1, 1, 1).float()  # 3 context + 4 steps; only the context is read
        frames[:, 3:] = 100  # Real future frames must never reach the model.
        actions = torch.arange(6).view(1, 6) * 10
        seen = []

        def sample(context, act):
            seen.append((context.flatten().tolist(), act.flatten().tolist()))
            return context[:, -1] + 1  # Next frame = last context frame + 1

        def ttc(context, act):
            return context[:, -1].flatten()

        predictions, pred_ttc = rollout(sample, frames, actions, 3, 4, ttc)
        self.assertEqual(predictions.flatten().tolist(), [3, 4, 5, 6])
        self.assertEqual(seen[0], ([0, 1, 2], [0, 10, 20]))
        self.assertEqual(seen[3], ([3, 4, 5], [30, 40, 50]))  # Entirely predicted context
        self.assertEqual(pred_ttc.flatten().tolist(), [2, 3, 4, 5])

    def test_window_starts_at_the_episode_start_and_cannot_cross_a_termination(self):
        obs = torch.arange(6).view(6, 1, 1, 1).float()
        episode = Episode(obs, torch.arange(6), torch.zeros(6), torch.zeros(6, dtype=torch.uint8),
                          torch.zeros(6, dtype=torch.uint8),
                          {"final_observation": torch.full((1, 1, 1), 6.0), "obs_ttc": torch.arange(6) * 0.5})
        frames, actions, ttc = episode_window(episode, 3, 3)
        self.assertEqual(frames.flatten().tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(actions.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(ttc.tolist(), [0, 0.5, 1, 1.5, 2, 2.5])
        self.assertEqual(episode_window(episode, 3, 4)[0].flatten().tolist(), [0, 1, 2, 3, 4, 5, 6])
        self.assertIsNone(episode_window(episode, 3, 4)[2])  # obs_ttc has no entry for the final frame
        episode.end[3] = 1  # Frame 4 is the final one
        self.assertIsNotNone(episode_window(episode, 3, 2))
        self.assertIsNone(episode_window(episode, 3, 3))

    def test_median_episode_uses_pooled_masked_mae_and_skips_episodes_without_vehicles(self):
        def totals(error, weight):
            return {"masked_absolute_error": error * weight, "mask_weight_channels": weight}
        episodes = [totals(0.3, 10), totals(0.1, 5), totals(0.9, 0), totals(0.2, 20), totals(0.5, 1)]
        self.assertEqual(median_episode(episodes), 3)  # MAEs 0.1, 0.2, 0.3, 0.5 -> lower median 0.2


if __name__ == "__main__":
    unittest.main()
