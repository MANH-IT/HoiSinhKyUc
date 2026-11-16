import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src import dip


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class DipTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.gray = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
        self.color = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

    def test_box_blur_matches_opencv(self):
        ours = dip.box_blur(self.gray, 3)
        ref = cv2.blur(self.gray, (3, 3), borderType=cv2.BORDER_REFLECT_101)
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 1
        )

    def test_gaussian_kernel_matches_opencv(self):
        ours = dip.gaussian_kernel(5, 1.0)
        ref = np.outer(
            cv2.getGaussianKernel(5, 1.0),
            cv2.getGaussianKernel(5, 1.0),
        )
        self.assertLessEqual(np.abs(ours - ref).max(), 1e-6)
        self.assertAlmostEqual(float(ours.sum()), 1.0, places=6)

    def test_gaussian_blur_matches_opencv(self):
        ours = dip.gaussian_blur(self.gray, 5, 1.0)
        ref = cv2.GaussianBlur(
            self.gray,
            (5, 5),
            1.0,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 2
        )

    def test_median_filter_matches_opencv(self):
        ours = dip.median_filter(self.gray, 3, padding="edge")
        ref = cv2.medianBlur(self.gray, 3)
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 1
        )

    def test_histogram_equalization_matches_opencv(self):
        ours = dip.histogram_equalization(self.gray)
        ref = cv2.equalizeHist(self.gray)
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 2
        )

    def test_histogram_equalization_uses_full_range(self):
        result = dip.histogram_equalization(self.gray)
        self.assertEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)

    def test_clahe_shape_and_dtype(self):
        result = dip.clahe(self.gray, clip_limit=2.0, tile_grid=(8, 8))
        self.assertEqual(result.shape, self.gray.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_clahe_increases_local_contrast(self):
        low = cv2.resize(
            self.gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_LINEAR,
        )
        result = dip.clahe(low, clip_limit=2.0, tile_grid=(8, 8))
        lap_before = cv2.Laplacian(low, cv2.CV_64F).var()
        lap_after = cv2.Laplacian(result, cv2.CV_64F).var()
        self.assertGreater(lap_after, lap_before)

    def test_clahe_reasonably_matches_opencv(self):
        ours = dip.clahe(self.gray, clip_limit=2.0, tile_grid=(8, 8))
        ref = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            self.gray
        )
        a = ours.astype(np.float64).ravel()
        b = ref.astype(np.float64).ravel()
        corr = np.corrcoef(a, b)[0, 1]
        self.assertGreater(corr, 0.8)

    def test_sobel_matches_opencv(self):
        gx, gy = dip.sobel_gradients(self.gray)
        ref_x = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
        ref_y = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
        self.assertLessEqual(np.abs(gx - ref_x).max(), 1)
        self.assertLessEqual(np.abs(gy - ref_y).max(), 1)

    def test_sobel_magnitude_dtype(self):
        result = dip.sobel_magnitude(self.gray)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, self.gray.shape)

    def test_erode_matches_opencv(self):
        ours = dip.erode(self.gray, 3)
        ref = cv2.erode(
            self.gray,
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_REPLICATE,
        )
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 1
        )

    def test_dilate_matches_opencv(self):
        ours = dip.dilate(self.gray, 3)
        ref = cv2.dilate(
            self.gray,
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_REPLICATE,
        )
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 1
        )

    def test_opening_closing_match_opencv(self):
        kernel = np.ones((3, 3), np.uint8)
        ours_open = dip.opening(self.gray, 3)
        ref_open = cv2.morphologyEx(
            self.gray,
            cv2.MORPH_OPEN,
            kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        ours_close = dip.closing(self.gray, 3)
        ref_close = cv2.morphologyEx(
            self.gray,
            cv2.MORPH_CLOSE,
            kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        self.assertLessEqual(
            np.abs(ours_open.astype(int) - ref_open.astype(int)).max(), 1
        )
        self.assertLessEqual(
            np.abs(ours_close.astype(int) - ref_close.astype(int)).max(), 1
        )

    def test_color_image_preserves_shape(self):
        result = dip.gaussian_blur(self.color, 5, 1.0)
        self.assertEqual(result.shape, self.color.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_border_mode_replicate_option(self):
        ours = dip.convolve2d(
            self.gray,
            dip.box_kernel(3),
            padding="edge",
        )
        ref = cv2.blur(self.gray, (3, 3), borderType=cv2.BORDER_REPLICATE)
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 1
        )


if __name__ == "__main__":
    unittest.main()
