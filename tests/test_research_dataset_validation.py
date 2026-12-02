import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.config import PROFILES
from research.datasets.ingest import build_source_manifest
from research.datasets.manifest import read_json, read_jsonl, write_json, write_jsonl
from research.datasets.pipeline import generate_dataset
from research.datasets.split import split_sources, write_splits
from research.datasets.validation import validate_dataset


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_dir = self.root / "source"
        self.source_dir.mkdir()
        rng = np.random.default_rng(23)
        for index in range(10):
            array = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
            Image.fromarray(array).save(self.source_dir / f"src_{index:02d}.png")
        self.output = self.root / "out"
        self.manifest, _, _, _ = build_source_manifest(
            self.source_dir,
            self.output,
            license_name="synthetic",
            consent="generated",
        )
        self.splits, self.split_metadata = split_sources(
            self.manifest["sources"],
            seed=5,
        )
        write_splits(self.output, self.splits, self.split_metadata)
        self.rows, _ = generate_dataset(
            self.manifest,
            self.output,
            self.splits,
            profile_name="moderate",
            seed=5,
            split="train",
            limit=3,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_valid_dataset_passes(self):
        result = validate_dataset(self.output)
        self.assertTrue(result["ok"], msg=str(result["errors"]))
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["checks"]["sample_count"], 3)

    def test_missing_file_is_detected(self):
        row = self.rows[0]
        (self.output / "generated" / row["degraded_filename"]).unlink()
        result = validate_dataset(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("thieu file degraded" in error for error in result["errors"]))

    def test_seed_mismatch_is_detected(self):
        rows = read_jsonl(self.output / "metadata" / "samples.jsonl")
        rows[0]["operations"][0]["seed"] += 1
        write_jsonl(self.output / "metadata" / "samples.jsonl", rows)
        result = validate_dataset(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("seed operation" in error for error in result["errors"]))

    def test_split_leakage_is_detected(self):
        source_id = self.rows[0]["source_id"]
        splits = read_json(self.output / "splits" / "split_manifest.json")
        splits_data = {
            name: read_json(self.output / "splits" / f"{name}.json")
            for name in ("train", "val", "test")
        }
        splits_data["val"].append(source_id)
        write_splits(self.output, splits_data, splits)
        result = validate_dataset(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("nhieu split" in error for error in result["errors"]))

    def test_duplicate_sample_id_is_detected(self):
        rows = read_jsonl(self.output / "metadata" / "samples.jsonl")
        rows.append(dict(rows[0]))
        write_jsonl(self.output / "metadata" / "samples.jsonl", rows)
        result = validate_dataset(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("sample_id trung" in error for error in result["errors"]))

    def test_corrupted_pair_is_detected(self):
        row = self.rows[0]
        path = self.output / "generated" / row["clean_filename"]
        path.write_bytes(b"not a png")
        result = validate_dataset(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("doc loi clean" in error for error in result["errors"]))

    def test_out_of_range_parameter_is_detected(self):
        rows = read_jsonl(self.output / "metadata" / "samples.jsonl")
        modified = False
        for op in rows[0]["operations"]:
            profile_op = PROFILES[rows[0]["profile"]][op["name"]]
            for key in list(op["params"]):
                range_key = f"{key}_range"
                if range_key in profile_op:
                    op["params"][key] = float(profile_op[range_key][1]) + 999.0
                    modified = True
                    break
            if modified:
                break
        self.assertTrue(modified)
        write_jsonl(self.output / "metadata" / "samples.jsonl", rows)
        result = validate_dataset(self.output)
        self.assertFalse(result["ok"])
        self.assertTrue(any("ngoai khoang" in error for error in result["errors"]))

    def test_mask_semantics_are_validated(self):
        rows = read_jsonl(self.output / "metadata" / "samples.jsonl")
        mask_name = f"masks/{rows[0]['sample_id']}_test.png"
        mask_path = self.output / "generated" / mask_name
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        array = np.zeros((48, 64), dtype=np.uint8)
        array[0, 0] = 128
        Image.fromarray(array, mode="L").save(mask_path)
        rows[0]["mask_filename"] = mask_name
        write_jsonl(self.output / "metadata" / "samples.jsonl", rows)
        result = validate_dataset(self.output)
        self.assertTrue(result["ok"])
        self.assertTrue(any("trung gian" in warning for warning in result["warnings"]))


if __name__ == "__main__":
    unittest.main()
