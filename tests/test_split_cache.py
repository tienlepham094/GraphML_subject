from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from load_dataset import build_stratified_split, load_split_indices


class SplitCacheTest(unittest.TestCase):
    def test_build_stratified_split_saves_three_files(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 2, 1, 0, 2], dtype=torch.long)

        with TemporaryDirectory() as tmpdir:
            split_dir = Path(tmpdir) / "splits"
            split_idx = build_stratified_split(labels, seed=7, split_dir=split_dir)

            self.assertTrue((split_dir / "train.pt").exists())
            self.assertTrue((split_dir / "valid.pt").exists())
            self.assertTrue((split_dir / "test.pt").exists())

            loaded = load_split_indices(split_dir)

            self.assertTrue(torch.equal(split_idx["train"], loaded["train"]))
            self.assertTrue(torch.equal(split_idx["valid"], loaded["valid"]))
            self.assertTrue(torch.equal(split_idx["test"], loaded["test"]))


if __name__ == "__main__":
    unittest.main()
