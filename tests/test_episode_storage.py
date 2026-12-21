from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.episode import Episode


def episode(obs):
    n = len(obs)
    return Episode(obs, torch.zeros(n, dtype=torch.long), torch.zeros(n), torch.zeros(n, dtype=torch.uint8),
                   torch.zeros(n, dtype=torch.uint8), {"obs_ttc": torch.arange(n, dtype=torch.float32)})


class EpisodeStorageTests(unittest.TestCase):
    def test_compressed_round_trip_is_exact(self):
        frames = torch.randint(0, 256, (5, 3, 8, 12), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0.pt"
            episode(frames).save(path)
            self.assertIn("obs_zlib", torch.load(path, weights_only=False))
            loaded = Episode.load(path)
        self.assertTrue(torch.equal(loaded.obs, frames.float().div(255).mul(2).sub(1)))
        self.assertTrue(torch.equal(loaded.info["obs_ttc"], torch.arange(5, dtype=torch.float32)))

    def test_final_observation_view_does_not_save_every_frame(self):
        frames = torch.zeros(200, 3, 48, 320, dtype=torch.uint8)
        ep = episode(frames[:-1])
        ep.info["final_observation"] = frames[-1]  # A view, as convert_and_process.py builds it.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0.pt"
            ep.save(path)
            self.assertLess(path.stat().st_size, 200_000)  # Uncompressed frames alone are 9.2 MB.

    def test_uncompressed_files_still_load(self):
        frames = torch.randint(0, 256, (5, 3, 8, 12), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0.pt"
            torch.save(episode(frames).__dict__, path)
            self.assertTrue(torch.equal(Episode.load(path).obs, frames.float().div(255).mul(2).sub(1)))


if __name__ == "__main__":
    unittest.main()
