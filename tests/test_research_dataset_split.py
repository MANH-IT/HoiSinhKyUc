import tempfile
import unittest
from pathlib import Path

from research.datasets.config import propose_split_ratios
from research.datasets.split import (
    allocate_counts,
    read_splits,
    split_index,
    split_sources,
    write_splits,
)


class DatasetSplitTests(unittest.TestCase):
    def setUp(self):
        self.sources = [{"source_id": f"src_{index:02d}"} for index in range(20)]

    def test_propose_ratios_scales_with_dataset_size(self):
        self.assertEqual(
            propose_split_ratios(5)["ratios"],
            {"train": 0.60, "val": 0.20, "test": 0.20},
        )
        self.assertEqual(
            propose_split_ratios(30)["ratios"],
            {"train": 0.70, "val": 0.15, "test": 0.15},
        )
        self.assertEqual(
            propose_split_ratios(100)["ratios"],
            {"train": 0.80, "val": 0.10, "test": 0.10},
        )
        with self.assertRaises(ValueError):
            propose_split_ratios(2)

    def test_allocate_counts_preserves_total(self):
        counts = allocate_counts(7, {"train": 0.7, "val": 0.2, "test": 0.1})
        self.assertEqual(sum(counts.values()), 7)
        with self.assertRaises(ValueError):
            allocate_counts(10, {"train": 0.5, "val": 0.2, "test": 0.2})

    def test_split_is_deterministic_with_seed(self):
        first, _ = split_sources(self.sources, seed=11)
        second, _ = split_sources(self.sources, seed=11)
        third, _ = split_sources(self.sources, seed=12)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)

    def test_split_has_no_source_leakage(self):
        splits, _ = split_sources(self.sources, seed=11)
        index = split_index(splits)
        self.assertEqual(len(index), len(self.sources))
        self.assertEqual(sum(len(ids) for ids in splits.values()), len(self.sources))

    def test_custom_ratios_are_honored(self):
        splits, metadata = split_sources(
            self.sources,
            seed=3,
            ratios={"train": 0.5, "val": 0.25, "test": 0.25},
        )
        self.assertEqual(metadata["ratios"]["train"], 0.5)
        self.assertEqual(len(splits["train"]), 10)
        self.assertEqual(len(splits["val"]), 5)

    def test_split_artifacts_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            splits, metadata = split_sources(self.sources, seed=11)
            write_splits(temporary, splits, metadata)
            loaded_splits, loaded_metadata = read_splits(temporary)
            self.assertEqual(loaded_splits, splits)
            self.assertEqual(loaded_metadata["seed"], 11)
            self.assertTrue((Path(temporary) / "splits" / "train.json").is_file())

    def test_duplicate_source_id_is_rejected(self):
        sources = self.sources + [self.sources[0]]
        with self.assertRaises(ValueError):
            split_sources(sources, seed=1)


if __name__ == "__main__":
    unittest.main()
