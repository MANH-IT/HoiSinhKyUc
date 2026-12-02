import unittest

import numpy as np

from research.dip.gamma import gamma_correct


class GammaTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(47)

    def test_gamma_one_is_identity_but_copies_input(self):
        image = self.rng.integers(0, 256, size=(12, 16), dtype=np.uint8)
        result = gamma_correct(image, gamma=1.0)
        np.testing.assert_array_equal(result, image)
        self.assertIsNot(result, image)

    def test_forward_gamma_matches_definition(self):
        image = self.rng.integers(0, 256, size=(24, 32), dtype=np.uint8)
        gamma = 1.7
        result = gamma_correct(image, gamma=gamma)
        expected = np.clip(
            np.rint((image.astype(np.float64) / 255.0) ** gamma * 255.0),
            0,
            255,
        ).astype(np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_gamma_direction_is_explicit(self):
        image = np.array([[64, 128, 192]], dtype=np.uint8)
        dark = gamma_correct(image, gamma=2.0)
        bright = gamma_correct(image, gamma=0.5)
        self.assertTrue(np.all(dark <= image))
        self.assertTrue(np.all(bright >= image))
        self.assertLess(int(dark[0, 1]), 128)
        self.assertGreater(int(bright[0, 1]), 128)

    def test_float_input_returns_normalized_float(self):
        image = np.array([[0.0, 0.25, 1.0]], dtype=np.float64)
        result = gamma_correct(image, gamma=2.0)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, [[0.0, 0.0625, 1.0]], atol=1e-12)

    def test_color_image_and_no_inplace(self):
        image = self.rng.integers(0, 256, size=(10, 12, 3), dtype=np.uint8)
        original = image.copy()
        result = gamma_correct(image, gamma=0.8)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(np.all(result <= 255))

    def test_output_dtype_override(self):
        image = np.array([[128]], dtype=np.uint8)
        result = gamma_correct(image, gamma=1.0, output_dtype=np.float32)
        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(float(result[0, 0]), 128.0 / 255.0, places=6)

    def test_invalid_inputs_raise(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            gamma_correct(image, gamma=0.0)
        with self.assertRaises(ValueError):
            gamma_correct(image, gamma=-1.0)
        with self.assertRaises(ValueError):
            gamma_correct(np.full((4, 4), -0.1))
        with self.assertRaises(ValueError):
            gamma_correct(np.full((4, 4), np.nan))
        with self.assertRaises(ValueError):
            gamma_correct(image, output_dtype=np.int16)


if __name__ == "__main__":
    unittest.main()
