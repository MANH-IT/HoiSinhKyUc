import unittest

import numpy as np

from research.datasets.degradation import (
    add_gaussian_noise,
    add_scratches,
    apply_fading,
    apply_missing_mask,
    create_missing_mask,
    gaussian_blur_degradation,
    jpeg_compression,
    resolution_degradation,
)


class DegradationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.flat = np.full((64, 64), 128, dtype=np.uint8)
        self.random = self.rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    def test_gaussian_noise_is_deterministic_and_scaled(self):
        first = add_gaussian_noise(self.flat, sigma=10.0, seed=9)
        second = add_gaussian_noise(self.flat, sigma=10.0, seed=9)
        other = add_gaussian_noise(self.flat, sigma=10.0, seed=10)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))
        self.assertEqual(first.dtype, np.uint8)
        self.assertGreater(float(first.std()), 7.0)
        self.assertLess(float(first.std()), 13.0)

    def test_gaussian_blur_reduces_high_frequency_variation(self):
        blurred = gaussian_blur_degradation(self.random, sigma=2.0, radius=6)
        self.assertEqual(blurred.shape, self.random.shape)
        self.assertEqual(blurred.dtype, np.uint8)
        self.assertLess(float(blurred.std()), float(self.random.std()) * 0.8)

    def test_scratches_are_masked_deterministic_and_visible(self):
        first, mask, details = add_scratches(
            self.flat,
            count=4,
            width_range=(1, 2),
            length_range=(0.1, 0.3),
            intensity_range=(30.0, 70.0),
            seed=4,
        )
        second, second_mask, second_details = add_scratches(
            self.flat,
            count=4,
            width_range=(1, 2),
            length_range=(0.1, 0.3),
            intensity_range=(30.0, 70.0),
            seed=4,
        )
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(mask, second_mask)
        self.assertEqual(details, second_details)
        self.assertEqual(len(details), 4)
        self.assertGreater(int(mask.sum()), 0)
        self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
        self.assertFalse(np.array_equal(first, self.flat))

    def test_missing_mask_is_irregular_and_bounded(self):
        mask, details = create_missing_mask(
            self.random,
            count=3,
            area_range=(0.005, 0.02),
            irregularity_range=(0.4, 0.8),
            seed=8,
        )
        self.assertEqual(mask.shape, self.random.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
        self.assertEqual(len(details), 3)
        self.assertTrue(all(6 <= item["points"] <= 12 for item in details))

    def test_apply_missing_mask_only_affects_masked_pixels(self):
        mask, _ = create_missing_mask(
            self.flat,
            count=1,
            area_range=(0.01, 0.02),
            irregularity_range=(0.5, 0.6),
            seed=2,
        )
        result = apply_missing_mask(self.flat, mask, fill_level=255.0)
        untouched = mask == 0
        np.testing.assert_array_equal(result[untouched], self.flat[untouched])
        self.assertGreater(int(result.max()), int(self.flat.max()))

    def test_fading_reduces_contrast_and_respects_brightness(self):
        faded = apply_fading(self.flat + np.arange(64, dtype=np.uint8), brightness=1.0, contrast=0.5, gamma=1.0)
        self.assertEqual(faded.dtype, np.uint8)
        self.assertEqual(faded.shape, self.flat.shape)
        self.assertLess(float(faded.std()), 10.0)
        dark = apply_fading(self.flat, brightness=0.8, contrast=1.0, gamma=1.0)
        self.assertLess(int(dark.mean()), int(self.flat.mean()))

    def test_jpeg_compression_is_lossy_but_shape_preserving(self):
        low = jpeg_compression(self.random, quality=30, subsampling=2)
        high = jpeg_compression(self.random, quality=95, subsampling=0)
        self.assertEqual(low.shape, self.random.shape)
        self.assertEqual(low.dtype, np.uint8)
        self.assertFalse(np.array_equal(low, self.random))
        self.assertGreaterEqual(
            float(np.mean(np.abs(high.astype(float) - self.random))),
            0.0,
        )

    def test_resolution_degradation_preserves_size(self):
        degraded = resolution_degradation(
            self.random,
            scale=0.5,
            down_filter="BILINEAR",
            up_filter="BICUBIC",
        )
        self.assertEqual(degraded.shape, self.random.shape)
        self.assertEqual(degraded.dtype, np.uint8)
        self.assertFalse(np.array_equal(degraded, self.random))
        identity = resolution_degradation(self.random, scale=1.0)
        np.testing.assert_array_equal(identity, self.random)

    def test_float_image_stays_normalized(self):
        image = self.rng.random((32, 40, 3), dtype=np.float64)
        result = add_gaussian_noise(image, sigma=0.03, seed=3)
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue(np.all(result >= 0.0))
        self.assertTrue(np.all(result <= 1.0))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            add_gaussian_noise(self.flat, sigma=-1.0, seed=1)
        with self.assertRaises(ValueError):
            gaussian_blur_degradation(self.flat, sigma=0.0)
        with self.assertRaises(ValueError):
            add_scratches(self.flat, count=-1, width_range=(1, 2), length_range=(0.1, 0.2), intensity_range=(1, 2), seed=1)
        with self.assertRaises(ValueError):
            create_missing_mask(self.flat, count=1, area_range=(0.2, 0.1), irregularity_range=(0.2, 0.3), seed=1)
        with self.assertRaises(ValueError):
            apply_missing_mask(self.flat, np.zeros((8, 8), dtype=np.uint8), fill_level=128)
        with self.assertRaises(ValueError):
            apply_fading(self.flat, brightness=1.0, contrast=1.0, gamma=0.0)
        with self.assertRaises(ValueError):
            jpeg_compression(self.flat, quality=0)
        with self.assertRaises(ValueError):
            resolution_degradation(self.flat, scale=1.5)


if __name__ == "__main__":
    unittest.main()
