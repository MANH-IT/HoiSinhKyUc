import unittest

import numpy as np

from research.dip.bilateral import bilateral_filter
from research.dip.noise import estimate_noise


class BilateralTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(43)

    def test_constant_image_is_unchanged(self):
        image = np.full((16, 20), 77, dtype=np.uint8)
        result = bilateral_filter(image, radius=2)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, image)

    def test_impulse_is_suppressed_but_not_fully_removed(self):
        image = np.full((16, 16), 20, dtype=np.uint8)
        image[8, 8] = 255
        result = bilateral_filter(
            image,
            radius=3,
            sigma_space=1.5,
            sigma_range=120.0,
        )
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(int(result[8, 8]), 20)
        self.assertLess(int(result[8, 8]), 255)

    def test_step_edge_is_preserved_away_from_boundary(self):
        image = np.zeros((24, 32), dtype=np.uint8)
        image[:, 16:] = 200
        result = bilateral_filter(image, radius=2, sigma_range=90.0)
        self.assertEqual(int(result[5, 3]), 0)
        self.assertEqual(int(result[5, 28]), 200)
        self.assertGreater(int(result[5, 15]), 0)
        self.assertLess(int(result[5, 15]), 200)

    def test_noise_is_reduces_on_flat_synthetic_image(self):
        clean = np.full((96, 96), 100.0)
        noisy = clean + self.rng.normal(0.0, 15.0, size=clean.shape)
        image = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
        before = estimate_noise(image)
        result = bilateral_filter(
            image,
            radius=2,
            sigma_space=1.5,
            sigma_range=20.0,
        )
        after = estimate_noise(result)
        self.assertLess(after, before * 0.75)

    def test_float_input_preserves_normalized_range(self):
        image = self.rng.random((20, 24), dtype=np.float64)
        result = bilateral_filter(image, radius=2)
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(np.all(result >= 0.0))
        self.assertTrue(np.all(result <= 1.0))

    def test_chunking_does_not_change_output(self):
        image = self.rng.integers(0, 256, size=(30, 36), dtype=np.uint8)
        full = bilateral_filter(image, radius=2, row_chunk=64)
        chunked = bilateral_filter(image, radius=2, row_chunk=7)
        np.testing.assert_array_equal(full, chunked)

    def test_invalid_inputs_raise(self):
        image = np.zeros((8, 8), dtype=np.uint8)
        color = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            bilateral_filter(color)
        with self.assertRaises(ValueError):
            bilateral_filter(image, radius=0)
        with self.assertRaises(ValueError):
            bilateral_filter(image, sigma_space=0.0)
        with self.assertRaises(ValueError):
            bilateral_filter(image, sigma_range=-1.0)
        with self.assertRaises(ValueError):
            bilateral_filter(image, row_chunk=0)
        with self.assertRaises(ValueError):
            bilateral_filter(np.full((4, 4), np.nan))


if __name__ == "__main__":
    unittest.main()
