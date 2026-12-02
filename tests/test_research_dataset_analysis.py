import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.analysis import analyze_dataset, write_analysis
from research.datasets.ingest import build_source_manifest
from research.datasets.manifest import read_json
from research.datasets.pipeline import generate_dataset
from research.datasets.split import split_sources, write_splits
from research.datasets.visualization import build_inspection_sheets, make_comparison_sheet


class DatasetAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_dir = self.root / "source"
        self.source_dir.mkdir()
        rng = np.random.default_rng(29)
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
        self.splits, self.split_metadata = split_sources(self.manifest["sources"], seed=3)
        write_splits(self.output, self.splits, self.split_metadata)
        self.rows, _ = generate_dataset(
            self.manifest,
            self.output,
            self.splits,
            profile_name="moderate",
            seed=3,
            split="train",
            limit=4,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_analyze_dataset_counts_and_distributions(self):
        report = analyze_dataset(self.output)
        self.assertEqual(report["counts"]["source_images"], 10)
        self.assertEqual(report["counts"]["generated_pairs"], 4)
        self.assertEqual(report["counts"]["splits"]["train"], 4)
        self.assertIn("moderate", report["profile_distribution"])
        self.assertTrue(report["size_distribution"])
        self.assertTrue(report["histograms"])
        self.assertTrue(
            report["scope"].startswith("synthetic degradation statistics")
        )

    def test_parameter_statistics_are_present(self):
        report = analyze_dataset(self.output)
        stats = report["parameter_statistics"]
        for key in (
            "noise_sigma_levels",
            "blur_sigma",
            "scratch_count",
            "missing_count",
            "jpeg_quality",
            "resolution_scale",
            "fading_brightness",
        ):
            self.assertIn(key, stats)

    def test_write_analysis_creates_artifact(self):
        report = write_analysis(self.output)
        path = self.output / "reports" / "analysis.json"
        self.assertTrue(path.is_file())
        self.assertEqual(read_json(path)["counts"]["generated_pairs"], report["counts"]["generated_pairs"])

    def test_comparison_sheet_writes_png(self):
        row = self.rows[0]
        clean = np.asarray(
            Image.open(self.output / "generated" / row["clean_filename"])
        )
        degraded = np.asarray(
            Image.open(self.output / "generated" / row["degraded_filename"])
        )
        path = self.output / "generated" / "inspection" / "manual.png"
        result = make_comparison_sheet(clean, degraded, None, row, path)
        self.assertTrue(result.is_file())
        self.assertEqual(Image.open(result).format, "PNG")

    def test_build_inspection_sheets(self):
        paths = build_inspection_sheets(self.output, limit=2)
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(path.is_file() for path in paths))


if __name__ == "__main__":
    unittest.main()
