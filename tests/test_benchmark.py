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
    from src import benchmark


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.images = [
            rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
            for _ in range(2)
        ]

    def test_degrade_is_deterministic_and_changes_image(self):
        first = benchmark.degrade(self.images[0], seed=4)
        second = benchmark.degrade(self.images[0], seed=4)
        other = benchmark.degrade(self.images[0], seed=5)
        self.assertTrue(np.array_equal(first, second))
        self.assertFalse(np.array_equal(first, other))
        self.assertFalse(np.array_equal(first, self.images[0]))

    def test_registry_contains_manual_and_opencv(self):
        names = set(benchmark.default_methods())
        self.assertIn("median_manual", names)
        self.assertIn("median_opencv", names)
        self.assertIn("clahe_manual", names)
        self.assertIn("preprocess_manual", names)

    def test_benchmark_images_returns_rows(self):
        methods = ["identity", "median_opencv", "median_manual"]
        rows = benchmark.benchmark_images(
            self.images,
            methods=methods,
            seed=1,
            repeat=1,
        )
        self.assertEqual(len(rows), len(self.images) * len(methods))
        for row in rows:
            for key in ("method", "image", "psnr", "ssim", "entropy", "time_ms"):
                self.assertIn(key, row)
            self.assertGreaterEqual(row["time_ms"], 0.0)

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            benchmark.benchmark_images(self.images, methods=["khong_ton_tai"])

    def test_summarize_averages_by_method(self):
        rows = benchmark.benchmark_images(
            self.images,
            methods=["identity"],
            seed=1,
            repeat=1,
        )
        summary = benchmark.summarize(rows)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["method"], "identity")
        self.assertEqual(summary[0]["images"], len(self.images))

    def test_format_markdown_contains_columns(self):
        rows = benchmark.benchmark_images(
            self.images,
            methods=["identity"],
            seed=1,
            repeat=1,
        )
        table = benchmark.format_markdown(benchmark.summarize(rows))
        self.assertIn("| Method |", table)
        self.assertIn("PSNR (dB)", table)
        self.assertIn("SSIM", table)
        self.assertIn("Time (ms)", table)

    def test_write_csv(self):
        rows = benchmark.benchmark_images(
            self.images,
            methods=["identity"],
            seed=1,
            repeat=1,
        )
        summary = benchmark.summarize(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = benchmark.write_csv(Path(directory) / "metrics.csv", summary)
            self.assertTrue(path.exists())
            text = path.read_text(encoding="utf-8")
            self.assertIn("method", text)
            self.assertIn("psnr", text)


if __name__ == "__main__":
    unittest.main()
