import unittest

import numpy as np

from research.dip.color import (
    bgr_to_gray,
    gray_to_rgb,
    rgb_to_gray,
    rgb_to_hsv,
)


class ColorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(41)

    def test_rgb_to_gray_hand_computed_value(self):
        image = np.array([[[10, 100, 200]]], dtype=np.uint8)
        result = rgb_to_gray(image)
        self.assertEqual(result.shape, (1, 1))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(int(result[0, 0]), 84)

    def test_rgb_to_gray_float_uses_normalized_input(self):
        image = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float64)
        result = rgb_to_gray(image)
        self.assertEqual(result.dtype, np.float64)
        self.assertAlmostEqual(float(result[0, 0]), 0.299, places=12)

    def test_bgr_order_is_explicit_and_different(self):
        image = np.array([[[10, 100, 200]]], dtype=np.uint8)
        rgb = int(rgb_to_gray(image)[0, 0])
        bgr = int(bgr_to_gray(image)[0, 0])
        self.assertEqual(bgr, 120)
        self.assertNotEqual(rgb, bgr)

    def test_gray_to_rgb_duplicates_channels(self):
        image = np.array([[0, 128, 255]], dtype=np.uint8)
        result = gray_to_rgb(image)
        self.assertEqual(result.shape, (1, 3, 3))
        self.assertEqual(result.dtype, np.uint8)
        expected = np.stack((image, image, image), axis=2)
        np.testing.assert_array_equal(result, expected)

    def test_rgb_to_hsv_primaries_and_achromatic(self):
        image = np.array(
            [
                [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                [[0, 0, 0], [128, 128, 128], [255, 255, 255]],
            ],
            dtype=np.uint8,
        )
        result = rgb_to_hsv(image)
        self.assertEqual(result.shape, (2, 3, 3))
        self.assertEqual(result.dtype, np.float64)
        self.assertAlmostEqual(float(result[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(result[0, 1, 0]), 120.0)
        self.assertAlmostEqual(float(result[0, 2, 0]), 240.0)
        self.assertTrue(np.all(result[0, :, 1] > 0.999))
        self.assertTrue(np.all(result[0, :, 2] > 0.999))
        self.assertTrue(np.all(result[1, :, 1] == 0.0))
        self.assertTrue(np.all(result[1, :, 0] == 0.0))

    def test_random_rgb_to_hsv_stays_in_declared_ranges(self):
        image = self.rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
        result = rgb_to_hsv(image)
        self.assertTrue(np.all(result[:, :, 0] >= 0.0))
        self.assertTrue(np.all(result[:, :, 0] < 360.0))
        self.assertTrue(np.all(result[:, :, 1:] >= 0.0))
        self.assertTrue(np.all(result[:, :, 1:] <= 1.0))

    def test_invalid_inputs_raise(self):
        gray = np.zeros((4, 4), dtype=np.uint8)
        color = np.zeros((4, 4, 3), dtype=np.uint8)
        bad_channels = np.zeros((4, 4, 4), dtype=np.uint8)
        bad_float = np.full((4, 4, 3), 2.0, dtype=np.float64)
        with_nan = np.full((4, 4, 3), np.nan, dtype=np.float64)

        with self.assertRaises(ValueError):
            rgb_to_gray(gray)
        with self.assertRaises(ValueError):
            rgb_to_gray(bad_channels)
        with self.assertRaises(ValueError):
            rgb_to_gray(color, channel_order="bgra")
        with self.assertRaises(ValueError):
            rgb_to_gray(bad_float)
        with self.assertRaises(ValueError):
            rgb_to_hsv(with_nan)
        with self.assertRaises(ValueError):
            gray_to_rgb(color)
        with self.assertRaises(TypeError):
            rgb_to_gray(np.zeros((4, 4, 3), dtype=np.int16))


if __name__ == "__main__":
    unittest.main()
