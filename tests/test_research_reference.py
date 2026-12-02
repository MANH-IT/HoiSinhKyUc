import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from research.dip.bilateral import bilateral_filter
    from research.dip.color import bgr_to_gray, rgb_to_hsv
    from research.dip.filters import gaussian_filter
    from research.dip.sharpen import unsharp_mask


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class ResearchReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(61)
        self.gray = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
        self.color = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

    def test_gray_conversion_matches_opencv(self):
        ours = bgr_to_gray(self.color)
        reference = cv2.cvtColor(self.color, cv2.COLOR_BGR2GRAY)
        self.assertLessEqual(
            np.abs(ours.astype(np.int16) - reference.astype(np.int16)).max(),
            1,
        )

    def test_hsv_conversion_matches_opencv_convention(self):
        ours = rgb_to_hsv(self.color)
        reference = cv2.cvtColor(self.color, cv2.COLOR_RGB2HSV)
        our_hue = np.rint(ours[:, :, 0] / 2.0) % 180.0
        our_saturation = np.rint(ours[:, :, 1] * 255.0)
        our_value = np.rint(ours[:, :, 2] * 255.0)

        hue_delta = np.abs(our_hue - reference[:, :, 0])
        hue_delta = np.minimum(hue_delta, 180.0 - hue_delta)
        self.assertLessEqual(hue_delta.max(), 3)
        self.assertLessEqual(
            np.abs(our_saturation - reference[:, :, 1]).max(),
            3,
        )
        self.assertLessEqual(
            np.abs(our_value - reference[:, :, 2]).max(),
            3,
        )

    def test_gaussian_filter_matches_opencv(self):
        ours = gaussian_filter(self.gray, sigma=1.2, radius=2)
        reference = cv2.GaussianBlur(
            self.gray,
            (5, 5),
            1.2,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertLessEqual(
            np.abs(ours.astype(np.int16) - reference.astype(np.int16)).max(),
            2,
        )

    def test_bilateral_filter_reasonably_matches_opencv(self):
        ours = bilateral_filter(
            self.gray,
            radius=2,
            sigma_space=1.5,
            sigma_range=25.0,
        )
        reference = cv2.bilateralFilter(self.gray, 5, 25.0, 1.5)
        delta = np.abs(ours.astype(np.float64) - reference.astype(np.float64))
        self.assertLessEqual(float(delta.mean()), 3.0)
        self.assertLessEqual(float(delta.max()), 25.0)

    def test_unsharp_matches_explicit_opencv_blur_formula(self):
        strength = 0.8
        sigma = 1.5
        ours = unsharp_mask(self.gray, strength=strength, sigma=sigma)
        blurred = cv2.GaussianBlur(self.gray, (0, 0), sigmaX=sigma)
        expected = np.clip(
            np.rint(
                self.gray.astype(np.float64)
                + strength
                * (self.gray.astype(np.float64) - blurred.astype(np.float64))
            ),
            0,
            255,
        ).astype(np.uint8)
        delta = np.abs(ours.astype(np.float64) - expected.astype(np.float64))
        self.assertLessEqual(float(delta.mean()), 2.0)
        self.assertLessEqual(float(delta.max()), 10.0)


if __name__ == "__main__":
    unittest.main()
