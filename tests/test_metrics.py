import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src import metrics


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class MetricsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.image = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

    def test_psnr_identical_is_infinite(self):
        self.assertEqual(metrics.psnr(self.image, self.image.copy()), float("inf"))

    def test_psnr_known_value(self):
        reference = np.zeros((8, 8), dtype=np.uint8)
        offset = np.ones((8, 8), dtype=np.uint8)
        expected = 10.0 * np.log10(255.0 ** 2)
        self.assertAlmostEqual(metrics.psnr(reference, offset), expected, places=4)

    def test_mse_and_mae(self):
        reference = np.zeros((4, 4), dtype=np.uint8)
        image = np.full((4, 4), 3, dtype=np.uint8)
        self.assertAlmostEqual(metrics.mse(reference, image), 9.0)
        self.assertAlmostEqual(metrics.mae(reference, image), 3.0)

    def test_ssim_identical_is_one(self):
        self.assertAlmostEqual(metrics.ssim(self.image, self.image.copy()), 1.0, places=6)

    def test_ssim_decreases_with_noise(self):
        rng = np.random.default_rng(3)
        noise = rng.normal(0, 25, self.image.shape)
        noisy = np.clip(self.image + noise, 0, 255).astype(np.uint8)
        score = metrics.ssim(self.image, noisy)
        self.assertLess(score, 1.0)
        self.assertGreater(score, 0.0)
        self.assertLess(score, metrics.ssim(self.image, self.image))

    def test_ssim_full_returns_map(self):
        score, ssim_map = metrics.ssim(self.image, self.image, full=True)
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertEqual(ssim_map.shape, self.gray.shape)

    def test_entropy_uniform_is_near_eight(self):
        rng = np.random.default_rng(5)
        uniform = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
        self.assertAlmostEqual(metrics.entropy(uniform), 8.0, delta=0.1)

    def test_entropy_constant_is_zero(self):
        constant = np.full((16, 16), 42, dtype=np.uint8)
        self.assertAlmostEqual(metrics.entropy(constant), 0.0)

    def test_entropy_normalized(self):
        value = metrics.entropy(self.image, normalized=True)
        self.assertLessEqual(value, 1.0)
        self.assertAlmostEqual(
            value,
            metrics.entropy(self.image) / 8.0,
            places=6,
        )

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            metrics.psnr(self.image, self.image[:20])
        with self.assertRaises(ValueError):
            metrics.ssim(self.image, self.image[:20])

    def test_evaluate_returns_expected_keys(self):
        values = metrics.evaluate(self.image, self.image)
        for key in ("psnr", "ssim", "mse", "mae", "entropy"):
            self.assertIn(key, values)
        self.assertEqual(values["mse"], 0.0)
        self.assertEqual(values["ssim"], 1.0)

    def test_no_reference_metrics_graceful(self):
        values = metrics.no_reference_metrics(self.image)
        self.assertIn("brisque", values)
        self.assertIn("niqe", values)
        for value in values.values():
            self.assertTrue(value is None or isinstance(value, float))


if __name__ == "__main__":
    unittest.main()
