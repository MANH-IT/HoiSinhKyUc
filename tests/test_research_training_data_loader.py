import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.manifest import write_jsonl
from research.training.config import DataConfig
from research.training.data_loader import DatasetError, PairDataset


def write_pair(
    root: Path,
    sample_id: str,
    *,
    split: str = "train",
    size: int = 16,
    mask: bool = True,
    licence: str = "test-licence",
    consent: str = "granted",
    bad_mask: bool = False,
) -> dict:
    generated = root / "generated"
    clean_name = f"clean/{sample_id}.png"
    degraded_name = f"degraded/{sample_id}.png"
    mask_name = f"masks/{sample_id}.png" if mask else None
    for relative, array in (
        (clean_name, np.full((size, size, 3), 120, np.uint8)),
        (degraded_name, np.full((size, size, 3), 60, np.uint8)),
    ):
        path = generated / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)
    if mask:
        values = np.zeros((size, size), np.uint8)
        values[2:5, 3:6] = 128 if bad_mask else 255
        path = generated / mask_name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(values).save(path)
    return {
        "sample_id": sample_id,
        "source_id": f"src-{sample_id}",
        "license": licence,
        "consent": consent,
        "split": split,
        "width": size,
        "height": size,
        "clean_filename": clean_name,
        "degraded_filename": degraded_name,
        "mask_filename": mask_name,
    }


def write_manifest(root: Path, rows: list) -> None:
    write_jsonl(root / "metadata" / "samples.jsonl", rows)


class PairDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, **kwargs) -> DataConfig:
        return DataConfig(root=str(self.root), **kwargs)

    def test_happy_path_returns_validated_triplet(self):
        rows = [
            write_pair(self.root, "a"),
            write_pair(self.root, "b"),
            write_pair(self.root, "c", split="val"),
        ]
        write_manifest(self.root, rows)
        dataset = PairDataset.from_config(self.config())
        self.assertEqual(len(dataset), 2)
        item = dataset[0]
        self.assertEqual(item["sample_id"], "a")
        self.assertEqual(item["lq"].shape, (16, 16, 3))
        self.assertEqual(item["lq"].dtype, np.uint8)
        self.assertEqual(item["mask"].dtype, np.float32)
        self.assertEqual(float(item["mask"].max()), 1.0)
        self.assertEqual(float(item["mask"].min()), 0.0)
        self.assertTrue(np.all(item["lq"] == 60))
        self.assertTrue(np.all(item["gt"] == 120))
        summary = dataset.summary()
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["licenses"], ["test-licence"])
        self.assertEqual(summary["consents"], ["granted"])

    def test_missing_file_rejected(self):
        row = write_pair(self.root, "a")
        (self.root / "generated" / row["degraded_filename"]).unlink()
        write_manifest(self.root, [row])
        with self.assertRaises(DatasetError):
            PairDataset.from_config(self.config())

    def test_corrupted_image_rejected(self):
        row = write_pair(self.root, "a")
        (self.root / "generated" / row["clean_filename"]).write_bytes(b"not an image")
        write_manifest(self.root, [row])
        dataset = PairDataset.from_config(self.config())
        with self.assertRaises(DatasetError):
            dataset[0]

    def test_non_binary_mask_rejected(self):
        row = write_pair(self.root, "a", bad_mask=True)
        write_manifest(self.root, [row])
        dataset = PairDataset.from_config(self.config())
        with self.assertRaises(DatasetError):
            dataset[0]

    def test_dimension_mismatch_rejected(self):
        row = write_pair(self.root, "a")
        path = self.root / "generated" / row["clean_filename"]
        Image.fromarray(np.full((12, 16, 3), 100, np.uint8)).save(path)
        write_manifest(self.root, [row])
        dataset = PairDataset.from_config(self.config())
        with self.assertRaises(DatasetError):
            dataset[0]

    def test_path_traversal_rejected(self):
        row = write_pair(self.root, "a")
        row["degraded_filename"] = "../outside.png"
        write_manifest(self.root, [row])
        with self.assertRaises(DatasetError):
            PairDataset.from_config(self.config())

    def test_provenance_can_be_relaxed_explicitly(self):
        row = write_pair(self.root, "a", licence="", consent="")
        write_manifest(self.root, [row])
        with self.assertRaises(DatasetError):
            PairDataset.from_config(self.config())
        dataset = PairDataset.from_config(self.config(require_provenance=False))
        self.assertEqual(len(dataset), 1)

    def test_limit_and_absent_mask(self):
        rows = [write_pair(self.root, "a", mask=False), write_pair(self.root, "b", mask=False)]
        write_manifest(self.root, rows)
        dataset = PairDataset.from_config(self.config(limit=1))
        self.assertEqual(len(dataset), 1)
        self.assertTrue(np.all(dataset[0]["mask"] == 0.0))

    def test_missing_metadata_rejected(self):
        with self.assertRaises(DatasetError):
            PairDataset.from_config(self.config())

    def test_empty_split_rejected(self):
        write_manifest(self.root, [write_pair(self.root, "a", split="val")])
        with self.assertRaises(DatasetError):
            PairDataset.from_config(self.config())


if __name__ == "__main__":
    unittest.main()
