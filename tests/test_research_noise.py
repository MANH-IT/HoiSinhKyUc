import unittest

import numpy as np

from research.dip.noise import estimate_noise, estimate_noise_mad


class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(59)

    def test_flat_gaussian_noise_is_estimated_within_tolerance(self):
        base = np.full((128, 128), 110.0)
        noisy = base + self.rng.normal(0.0, 12.0, size=base.shape)
        image = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
        estimate = estimate_noise(image)
        self.assertGreater(estimate, 12.0 * 0.75)
        self.assertLess(estimate, 12.0 * 1.25)

    def test_float_noise_uses_normalized_units(self):
        sigma_levels = 18.0
        base = np.full((96, 96), 0.4)
        noisy = base + self.rng.normal(
            0.0,
            sigma_levels / 255.0,
            size=base.shape,
        )
        image = np.clip(noisy, 0.0, 1.0)
        estimate = estimate_noise(image)
        expected = sigma_levels / 255.0
        self.assertGreater(estimate, expected * 0.7)
        self.assertLess(estimate, expected * 1.3)

    def test_clean_flat_image_is_near_zero(self):
        image = np.full((64, 64), 128, dtype=np.uint8)
        estimate = estimate_noise_mad(image)
        self.assertLess(estimate, 0.5)

    def test_structured_edges_raise_estimate_but_stay_finite(self):
        flat = np.full((64, 64), 100, dtype=np.uint8)
        stepped = flat.copy()
        stepped[:, 32:] = 190
        flat_estimate = estimate_noise(flat)
        step_estimate = estimate_noise(stepped)
        self.assertTrue(np.isfinite(step_estimate))
        self.assertGreaterEqual(step_estimate, flat_estimate)

    def test_color_image_returns_single_value(self):
        image = self.rng.integers(0, 256, size=(48, 56, 3), dtype=np.uint8)
        estimate = estimate_noise(image)
        self.assertIsInstance(estimate, float)
        self.assertGreaterEqual(estimate, 0.0)

    def test_invalid_inputs_raise(self):
        image = np.zeros((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            estimate_noise(image, sigma=0.0)
        with self.assertRaises(ValueError):
            estimate_noise(image, radius=0)
        with self.assertRaises(ValueError):
            estimate_noise(image, padding="wrap")
        with self.assertRaises(ValueError):
            estimate_noise(np.full((4, 4), np.nan))


if __name__ == "__main__":
    unittest.main()
