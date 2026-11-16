import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.postprocess import (
        auto_white_balance,
        finish,
        smooth_chroma,
    )
    from src.preprocessing import unsharp_mask


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class PostprocessTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.image = rng.integers(
            0,
            256,
            size=(48, 64, 3),
            dtype=np.uint8,
        )

    def test_smooth_chroma_preserves_shape_and_dtype(self):
        result = smooth_chroma(self.image, strength=0.6)
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_smooth_chroma_zero_strength_returns_copy(self):
        result = smooth_chroma(self.image, strength=0.0)
        self.assertTrue(np.array_equal(result, self.image))
        self.assertIsNot(result, self.image)

    def test_smooth_chroma_keeps_luminance(self):
        gradient = np.tile(
            np.linspace(40, 210, 64, dtype=np.uint8),
            (48, 1),
        )
        image = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
        image[:, :, 0] = np.clip(image[:, :, 0].astype(np.int16) + 15, 0, 255)
        result = smooth_chroma(image, strength=0.8)
        before = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        after = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.int16)
        max_delta = np.abs(before - after).max()
        self.assertLessEqual(max_delta, 3)

    def test_smooth_chroma_reduces_color_spread(self):
        noisy = cv2.GaussianBlur(self.image, (0, 0), 2.0)
        result = smooth_chroma(noisy, strength=1.0)
        lab_before = cv2.cvtColor(noisy, cv2.COLOR_BGR2LAB)
        lab_after = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        spread_before = lab_before[:, :, 1:].std()
        spread_after = lab_after[:, :, 1:].std()
        self.assertLess(spread_after, spread_before)

    def test_auto_white_balance_reduces_cast(self):
        gradient = np.tile(
            np.linspace(40, 210, 32, dtype=np.uint8),
            (32, 1),
        )
        cast = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
        cast[:, :, 0] = np.clip(cast[:, :, 0].astype(np.int16) + 45, 0, 255)
        cast[:, :, 1] = np.clip(cast[:, :, 1].astype(np.int16) + 20, 0, 255)
        result = auto_white_balance(cast, strength=1.0)
        before_spread = float(
            np.ptp([cast[:, :, c].mean() for c in range(3)])
        )
        after_spread = float(
            np.ptp([result[:, :, c].mean() for c in range(3)])
        )
        self.assertLess(after_spread, before_spread)

    def test_auto_white_balance_skips_grayscale(self):
        gray = np.full((16, 16), 120, dtype=np.uint8)
        result = auto_white_balance(gray, strength=1.0)
        self.assertTrue(np.array_equal(result, gray))

    def test_thresholded_sharpen_leaves_flat_area(self):
        flat = np.full((32, 32, 3), 128, dtype=np.uint8)
        result = unsharp_mask(
            flat,
            amount=1.0,
            radius=2.0,
            threshold=5.0,
        )
        self.assertTrue(np.array_equal(result, flat))

    def test_finish_preserves_shape(self):
        result = finish(
            self.image,
            sharpen=0.4,
            chroma_smooth=0.5,
            white_balance=0.2,
        )
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
