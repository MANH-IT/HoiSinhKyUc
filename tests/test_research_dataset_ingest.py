import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.ingest import (
    build_source_manifest,
    load_image,
    scan_sources,
)
from research.datasets.manifest import read_json


class DatasetIngestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_dir = self.root / "source"
        self.source_dir.mkdir()
        rng = np.random.default_rng(5)
        rgb = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        gray = rng.integers(0, 256, size=(40, 56), dtype=np.uint8)
        Image.fromarray(rgb).save(self.source_dir / "color.png")
        Image.fromarray(gray).save(self.source_dir / "gray.png")
        (self.source_dir / "empty.png").write_bytes(b"")

    def tearDown(self):
        self.temporary.cleanup()

    def test_scan_reads_rgb_and_grayscale(self):
        entries, report = scan_sources(self.source_dir)
        valid = {entry["source_id"]: entry for entry in entries if entry["valid"]}
        self.assertEqual(report["found"], 3)
        self.assertEqual(report["valid"], 2)
        self.assertEqual(valid["color"]["mode"], "RGB")
        self.assertEqual(valid["gray"]["mode"], "L")
        self.assertEqual(valid["color"]["width"], 64)
        self.assertEqual(valid["color"]["height"], 48)
        self.assertEqual(len(valid["color"]["sha256"]), 64)

    def test_empty_file_is_reported(self):
        _, report = scan_sources(self.source_dir)
        self.assertEqual(report["empty_or_corrupt"], 1)
        empty = next(
            entry for entry in report["entries"] if entry["source_id"] == "empty"
        )
        self.assertFalse(empty["valid"])
        self.assertTrue(any("file rong" in issue for issue in empty["issues"]))

    def test_corrupt_file_is_reported(self):
        (self.source_dir / "bad.png").write_bytes(b"not an image")
        _, report = scan_sources(self.source_dir)
        self.assertEqual(report["empty_or_corrupt"], 2)

    def test_duplicate_and_filename_collision_are_reported(self):
        nested = self.source_dir / "nested"
        nested.mkdir()
        Image.open(self.source_dir / "color.png").save(nested / "color.png")
        _, report = scan_sources(self.source_dir)
        self.assertEqual(report["duplicates"], 1)
        self.assertEqual(report["filename_collisions"], 2)

    def test_build_source_manifest_writes_artifacts(self):
        manifest, report, manifest_path, report_path = build_source_manifest(
            self.source_dir,
            self.root / "out",
            license_name="synthetic",
            consent="generated",
        )
        self.assertEqual(manifest["source_count"], 2)
        self.assertTrue(manifest_path.is_file())
        self.assertTrue(report_path.is_file())
        reloaded = read_json(manifest_path)
        self.assertEqual(len(reloaded["sources"]), report["valid"])

    def test_load_image_checks_dimensions_and_suffix(self):
        loaded = load_image(self.source_dir / "color.png", min_size=16, max_size=100)
        self.assertEqual(loaded["array"].dtype, np.uint8)
        self.assertEqual(loaded["array"].shape, (48, 64, 3))
        with self.assertRaises(ValueError):
            load_image(self.source_dir / "color.png", min_size=64)
        with self.assertRaises(ValueError):
            load_image(self.source_dir / "empty.png")
        unknown = self.root / "unknown.txt"
        unknown.write_bytes(b"x")
        with self.assertRaises(ValueError):
            load_image(unknown)


if __name__ == "__main__":
    unittest.main()
