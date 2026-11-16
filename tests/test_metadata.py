import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.metadata import (
        STATUS_APPROVED,
        STATUS_DRAFT,
        STATUS_REVIEWED,
        build_record,
        compute_hash,
        list_pending,
        read_sidecar,
        sidecar_path,
        update_status,
        verify_source,
        write_sidecar,
    )
    from src.pipeline import PipelineConfig, restore_image


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.input_path = self.root / "input.jpg"
        self.output_path = self.root / "output.png"
        rng = np.random.default_rng(77)
        image = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(self.input_path), image)
        config = PipelineConfig(clahe=0.0, sharpen=0.0, upscale=1)
        restore_image(
            str(self.input_path),
            str(self.output_path),
            config,
            write_metadata=True,
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_compute_hash_matches_sha256(self):
        digest = hashlib.sha256()
        with self.input_path.open("rb") as handle:
            digest.update(handle.read())
        self.assertEqual(compute_hash(self.input_path), digest.hexdigest())

    def test_sidecar_exists_and_valid(self):
        path = sidecar_path(self.output_path)
        self.assertTrue(path.exists())
        record = read_sidecar(self.output_path)
        self.assertIsNotNone(record)
        self.assertEqual(record["review"]["status"], STATUS_DRAFT)
        self.assertIn("pipeline", record)
        self.assertIn("source", record)

    def test_sidecar_stores_hash(self):
        record = read_sidecar(self.output_path)
        self.assertEqual(record["source"]["sha256"], compute_hash(self.input_path))

    def test_verify_source_true(self):
        record = read_sidecar(self.output_path)
        self.assertTrue(verify_source(record, self.input_path))

    def test_verify_source_false_on_changed_input(self):
        other = self.root / "other.jpg"
        cv2.imwrite(str(other), np.zeros((8, 8, 3), dtype=np.uint8))
        record = read_sidecar(self.output_path)
        self.assertFalse(verify_source(record, other))

    def test_update_status(self):
        update_status(
            self.output_path,
            STATUS_APPROVED,
            reviewer="tester",
            notes="ok",
        )
        record = read_sidecar(self.output_path)
        self.assertEqual(record["review"]["status"], STATUS_APPROVED)
        self.assertEqual(record["review"]["reviewer"], "tester")
        self.assertEqual(record["review"]["notes"], "ok")

    def test_update_status_invalid_raises(self):
        with self.assertRaises(ValueError):
            update_status(self.output_path, "khong_hop_le")

    def test_build_record_invalid_status_raises(self):
        config = PipelineConfig()
        with self.assertRaises(ValueError):
            build_record(
                self.input_path,
                self.output_path,
                config,
                status="khong_hop_le",
            )

    def test_list_pending(self):
        items = list_pending(self.root)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][1], STATUS_DRAFT)

    def test_approved_not_pending(self):
        update_status(self.output_path, STATUS_APPROVED)
        items = list_pending(self.root)
        self.assertEqual(len(items), 0)

    def test_write_sidecar_roundtrip(self):
        record = read_sidecar(self.output_path)
        path = write_sidecar(self.output_path, record)
        self.assertTrue(path.exists())
        reloaded = read_sidecar(self.output_path)
        self.assertEqual(reloaded["version"], record["version"])


if __name__ == "__main__":
    unittest.main()
