import unittest

import numpy as np

from research.dip.filters import blur_levels
from research.dip.sharpen import unsharp_mask
from research.dip._common import from_levels, to_float_levels


class UnsharpTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(53)

    def test_strength_zero_is_identity(self):
        image = self.rng.integers(0, 256, size=(16, 20), dtype=np.uint8)
        result = unsharp_mask(image, strength=0.0)
        np.testing.assert_array_equal(result, image)

    def test_flat_image_is_unchanged(self):
        image = np.full((16, 16), 90, dtype=np.uint8)
        result = unsharp_mask(image, strength=2.0, sigma=1.2)
        np.testing.assert_array_equal(result, image)

    def test_matches_explicit_formula_without_threshold(self):
        image = self.rng.integers(0, 256, size=(20, 24), dtype=np.uint8)
        levels = to_float_levels(image)
        blurred = blur_levels(levels, sigma=1.4)
        expected = from_levels(levels + 0.8 * (levels - blurred), image)
        result = unsharp_mask(image, strength=0.8, sigma=1.4)
        np.testing.assert_array_equal(result, expected)

    def test_step_edge_gains_overshoot(self):
        image = np.zeros((32, 48), dtype=np.uint8)
        image[:, 24:] = 180
        result = unsharp_mask(image, strength=1.5, sigma=1.2)
        self.assertEqual(int(result.min()), 0)
        self.assertGreater(int(result.max()), 180)

    def test_threshold_leaves_flat_regions_untouched(self):
        image = np.full((12, 12), 100, dtype=np.uint8)
        result = unsharp_mask(image, strength=3.0, threshold=5.0)
        np.testing.assert_array_equal(result, image)

    def test_float_image_stays_normalized(self):
        image = self.rng.random((14, 18), dtype=np.float64)
        result = unsharp_mask(image, strength=0.7, sigma=1.0)
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue(np.all(result >= 0.0))
        self.assertTrue(np.all(result <= 1.0))

    def test_color_shape_is_preserved(self):
        image = self.rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
        result = unsharp_mask(image, strength=0.5)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_inputs_raise(self):
        image = np.zeros((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            unsharp_mask(image, strength=-0.1)
        with self.assertRaises(ValueError):
            unsharp_mask(image, sigma=0.0)
        with self.assertRaises(ValueError):
            unsharp_mask(image, threshold=-1.0)
        with self.assertRaises(ValueError):
            unsharp_mask(image, padding="wrap")
        with self.assertRaises(ValueError):
            unsharp_mask(np.full((4, 4), np.nan))


if __name__ == "__main__":
    unittest.main()
