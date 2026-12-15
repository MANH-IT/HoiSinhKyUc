import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.quality import analyze, format_report, noise, sharpness


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class QualityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.image = rng.integers(
            0,
            256,
            size=(40, 50, 3),
            dtype=np.uint8,
        )

    def test_analyze_returns_expected_keys(self):
        report = analyze(self.image)
        for key in (
            "width",
            "height",
            "brightness",
            "contrast",
            "sharpness",
            "colorfulness",
            "noise",
        ):
            self.assertIn(key, report)
        self.assertEqual(report["width"], 50)
        self.assertEqual(report["height"], 40)
        self.assertGreater(report["sharpness"], 0)
        self.assertGreater(report["colorfulness"], 0)

    def test_analyze_handles_grayscale(self):
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        report = analyze(gray)
        self.assertEqual(report["width"], 50)
        self.assertIn("clipping", report)

    def test_format_report_contains_metric_names(self):
        report = format_report(analyze(self.image), analyze(self.image))
        self.assertIn("Laplacian sharpness", report)
        self.assertIn("Colorfulness", report)

    def test_sharpness_matches_cv2_laplacian_within_one_percent(self):
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        reference = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        current = sharpness(self.image)
        self.assertLess(abs(current - reference) / max(reference, 1e-9), 0.01)

    def test_noise_matches_cv2_gaussian_within_one_percent(self):
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        smoothed = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
        residual = gray.astype(np.float32) - smoothed.astype(np.float32)
        reference = float(np.median(np.abs(residual)) * 1.4826)
        current = noise(self.image)
        self.assertLess(abs(current - reference) / max(reference, 1e-9), 0.01)

    def test_quality_matches_on_real_sample_within_one_percent(self):
        sample = Path("data/samples/chan_dung_goc.png")
        if not sample.exists():
            self.skipTest("khong co anh mau")
        image = cv2.imread(str(sample), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        reference_sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        smoothed = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
        residual = gray.astype(np.float32) - smoothed.astype(np.float32)
        reference_noise = float(np.median(np.abs(residual)) * 1.4826)
        self.assertLess(
            abs(sharpness(image) - reference_sharp) / max(reference_sharp, 1e-9),
            0.01,
        )
        self.assertLess(
            abs(noise(image) - reference_noise) / max(reference_noise, 1e-9),
            0.01,
        )


if __name__ == "__main__":
    unittest.main()
