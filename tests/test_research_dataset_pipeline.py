import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.config import PROFILES, derive_seed
from research.datasets.ingest import build_source_manifest
from research.datasets.manifest import read_jsonl
from research.datasets.pipeline import (
    compose_degradation,
    generate_dataset,
    generate_pair,
    sample_operations,
)
from research.datasets.split import split_sources, write_splits


class DatasetPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_dir = self.root / "source"
        self.source_dir.mkdir()
        rng = np.random.default_rng(19)
        for index in range(10):
            array = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
            Image.fromarray(array).save(self.source_dir / f"src_{index:02d}.png")
        self.manifest, _, _, _ = build_source_manifest(
            self.source_dir,
            self.root / "out",
            license_name="synthetic",
            consent="generated",
        )
        self.splits, self.split_metadata = split_sources(
            self.manifest["sources"],
            seed=11,
        )
        write_splits(self.root / "out", self.splits, self.split_metadata)
        self.source = self.manifest["sources"][0]

    def tearDown(self):
        self.temporary.cleanup()

    def test_sample_operations_is_deterministic(self):
        first = sample_operations(PROFILES["moderate"], seed=123)
        second = sample_operations(PROFILES["moderate"], seed=123)
        self.assertEqual(first, second)
        for index, op in enumerate(first):
            self.assertEqual(op["seed"], derive_seed(123, op["name"], index))

    def test_zero_probability_profile_produces_no_operations(self):
        profile = {}
        for name, config in PROFILES["mild"].items():
            if name == "shuffle_non_jpeg":
                profile[name] = config
            else:
                updated = dict(config)
                updated["probability"] = 0.0
                profile[name] = updated
        self.assertEqual(sample_operations(profile, seed=1), [])

    def test_fixed_profile_samples_within_ranges(self):
        profile = {}
        for name, config in PROFILES["mild"].items():
            if name == "shuffle_non_jpeg":
                profile[name] = config
            else:
                updated = dict(config)
                updated["probability"] = 1.0
                profile[name] = updated
        operations = sample_operations(profile, seed=5)
        names = [op["name"] for op in operations]
        self.assertEqual(set(names), set(profile) - {"shuffle_non_jpeg"})
        self.assertTrue(operations[-1]["name"] == "jpeg")
        by_name = {op["name"]: op["params"] for op in operations}
        self.assertLessEqual(by_name["noise"]["sigma"], 6.0)
        self.assertGreaterEqual(by_name["blur"]["sigma"], 0.4)
        self.assertTrue(1 <= by_name["jpeg"]["quality"] <= 100)

    def test_compose_degradation_is_deterministic(self):
        operations = sample_operations(PROFILES["moderate"], seed=77)
        first_image, first_mask = compose_degradation(
            np.full((48, 64, 3), 130, dtype=np.uint8),
            operations,
        )
        second_image, second_mask = compose_degradation(
            np.full((48, 64, 3), 130, dtype=np.uint8),
            operations,
        )
        np.testing.assert_array_equal(first_image, second_image)
        np.testing.assert_array_equal(first_mask, second_mask)

    def test_generate_pair_writes_files_and_metadata(self):
        row = generate_pair(
            self.source,
            self.root / "out",
            profile_name="moderate",
            profile=PROFILES["moderate"],
            seed=101,
            split="train",
        )
        output = self.root / "out"
        self.assertTrue((output / "generated" / row["clean_filename"]).is_file())
        self.assertTrue((output / "generated" / row["degraded_filename"]).is_file())
        self.assertEqual(row["source_id"], self.source["source_id"])
        self.assertEqual(row["split"], "train")
        self.assertEqual(len(row["sha256_clean"]), 64)
        self.assertEqual(len(row["sha256_degraded"]), 64)
        self.assertTrue(row["engine_version"].startswith("phase2"))

    def test_generate_dataset_respects_limit_and_append(self):
        rows, path = generate_dataset(
            self.manifest,
            self.root / "out",
            self.splits,
            profile_name="mild",
            seed=11,
            split="train",
            limit=2,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(read_jsonl(path)), 2)
        more, path = generate_dataset(
            self.manifest,
            self.root / "out",
            self.splits,
            profile_name="severe",
            seed=12,
            split="train",
            start=2,
            limit=1,
            append=True,
        )
        self.assertEqual(len(more), 1)
        self.assertEqual(len(read_jsonl(path)), 3)

    def test_invalid_profile_and_limit_raise(self):
        with self.assertRaises(ValueError):
            generate_dataset(
                self.manifest,
                self.root / "out",
                self.splits,
                profile_name="unknown",
            )
        with self.assertRaises(ValueError):
            generate_dataset(
                self.manifest,
                self.root / "out",
                self.splits,
                limit=0,
            )
        with self.assertRaises(ValueError):
            sample_operations({"probability": 1.0}, seed=1)


if __name__ == "__main__":
    unittest.main()
