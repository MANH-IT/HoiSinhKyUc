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
    from src.batch import (
        build_report,
        collect_images,
        output_path_for,
        process_batch,
        write_report,
    )
    from src.pipeline import PipelineConfig


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()
        self.output_dir = self.root / "output"

        rng = np.random.default_rng(53)
        self.image = rng.integers(
            0,
            256,
            size=(24, 32, 3),
            dtype=np.uint8,
        )
        cv2.imwrite(str(self.input_dir / "a.jpg"), self.image)
        cv2.imwrite(str(self.input_dir / "b.png"), self.image)
        (self.input_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    def tearDown(self):
        self.tempdir.cleanup()

    def test_collect_images_filters_extensions(self):
        images = collect_images(self.input_dir)
        names = sorted(path.name for path in images)
        self.assertEqual(names, ["a.jpg", "b.png"])

    def test_collect_images_recursive(self):
        nested = self.input_dir / "sub"
        nested.mkdir()
        cv2.imwrite(str(nested / "c.png"), self.image)
        flat = collect_images(self.input_dir)
        deep = collect_images(self.input_dir, recursive=True)
        self.assertEqual(len(flat), 2)
        self.assertEqual(len(deep), 3)

    def test_collect_images_single_file(self):
        images = collect_images(self.input_dir / "a.jpg")
        self.assertEqual(len(images), 1)

    def test_output_path_preserves_relative_tree(self):
        source = self.input_dir / "sub" / "c.jpg"
        target = output_path_for(
            source,
            self.input_dir,
            self.output_dir,
            fmt="png",
        )
        self.assertEqual(
            target,
            self.output_dir / "sub" / "c.png",
        )

    def test_process_batch_writes_outputs_and_report(self):
        config = PipelineConfig(
            clahe=0.0,
            sharpen=0.0,
            sharpen_threshold=0.0,
            chroma_smooth=0.0,
            white_balance=0.0,
            upscale=1,
        )
        images = collect_images(self.input_dir)
        results = process_batch(
            images,
            self.output_dir,
            config,
            fmt="png",
            dpi=300,
            input_root=self.input_dir,
        )
        report = build_report(results)
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["ok"], 2)
        self.assertEqual(report["failed"], 0)
        self.assertTrue((self.output_dir / "a.png").exists())
        self.assertTrue((self.output_dir / "b.png").exists())
        for entry in results:
            self.assertIn("before", entry)
            self.assertIn("after", entry)

    def test_process_batch_reports_errors(self):
        broken = self.input_dir / "broken.png"
        broken.write_bytes(b"not an image")
        config = PipelineConfig(clahe=0.0, sharpen=0.0, upscale=1)
        images = collect_images(self.input_dir)
        results = process_batch(
            images,
            self.output_dir,
            config,
            input_root=self.input_dir,
        )
        errors = [entry for entry in results if entry["status"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("broken.png", errors[0]["input"])

    def test_process_batch_skip_existing(self):
        config = PipelineConfig(clahe=0.0, sharpen=0.0, upscale=1)
        images = collect_images(self.input_dir)
        process_batch(
            images,
            self.output_dir,
            config,
            input_root=self.input_dir,
        )
        results = process_batch(
            images,
            self.output_dir,
            config,
            input_root=self.input_dir,
            skip_existing=True,
        )
        self.assertTrue(
            all(entry["status"] == "skipped" for entry in results)
        )

    def test_write_report(self):
        results = [
            {
                "input": "a.jpg",
                "output": "a.png",
                "status": "ok",
                "error": None,
            }
        ]
        report_path = self.root / "report.json"
        report = write_report(results, report_path)
        self.assertTrue(report_path.exists())
        self.assertEqual(report["ok"], 1)


if __name__ == "__main__":
    unittest.main()
