import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.quality import analyze, format_report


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


if __name__ == "__main__":
    unittest.main()
