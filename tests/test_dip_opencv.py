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
class DipOpenCVTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.gray = rng.integers(0, 256, size=(32, 40), dtype=np.uint8)
        self.color = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
        self.kernel = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        )

    def test_convolution_matches_opencv_filter2d(self):
        ours = dip.convolution(self.gray, self.kernel, padding="reflect")
        ref = cv2.filter2D(
            self.gray,
            cv2.CV_64F,
            self.kernel[::-1, ::-1],
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertEqual(ours.dtype, np.float64)
        self.assertLessEqual(np.abs(ours - ref).max(), 1e-9)

    def test_convolution_hand_computed_small_matrix(self):
        image = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        kernel = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
        expected = np.array(
            [[7.0, 11.0, 11.0], [17.0, 25.0, 23.0], [19.0, 29.0, 23.0]]
        )
        result = dip.convolution(image, kernel, padding="constant")
        np.testing.assert_allclose(result, expected)

    def test_convolution_does_not_clip_float_output(self):
        image = np.full((5, 5), 255, dtype=np.uint8)
        kernel = np.full((3, 3), 2.0)
        result = dip.convolution(image, kernel)
        self.assertEqual(result.dtype, np.float64)
        self.assertGreater(float(result.max()), 255.0)

    def test_padding_aliases(self):
        np.testing.assert_array_equal(
            dip.convolution(self.gray, self.kernel, padding="zero"),
            dip.convolution(self.gray, self.kernel, padding="constant"),
        )
        np.testing.assert_array_equal(
            dip.convolution(self.gray, self.kernel, padding="replicate"),
            dip.convolution(self.gray, self.kernel, padding="edge"),
        )

    def test_gaussian_kernel_aliases_and_validation(self):
        a = dip.gaussian_kernel(5, 1.0)
        b = dip.gaussian_kernel(kernel_size=5, sigma=1.0)
        c = dip.gaussian_kernel(size=5, sigma=1.0)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(a, c)
        self.assertAlmostEqual(float(a.sum()), 1.0, places=12)
        with self.assertRaises(ValueError):
            dip.gaussian_kernel(4, 1.0)
        with self.assertRaises(ValueError):
            dip.gaussian_kernel(5, 0.0)

    def test_gaussian_filter_matches_opencv(self):
        ours = dip.gaussian_filter(self.gray, kernel_size=5, sigma=1.2)
        ref = cv2.GaussianBlur(
            self.gray,
            (5, 5),
            1.2,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertEqual(ours.dtype, np.uint8)
        self.assertLessEqual(
            np.abs(ours.astype(int) - ref.astype(int)).max(), 1
        )

    def test_gaussian_filter_preserves_float_dtype(self):
        image = self.gray.astype(np.float64) / 255.0
        result = dip.gaussian_filter(image, 5, 1.2)
        self.assertEqual(result.dtype, np.float64)
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_median_filter_matches_opencv(self):
        ours = dip.median_filter(self.gray, kernel_size=5)
        ref = cv2.medianBlur(self.gray, 5)
        self.assertEqual(ours.dtype, np.uint8)
        np.testing.assert_array_equal(ours, ref)

    def test_median_filter_size_alias(self):
        np.testing.assert_array_equal(
            dip.median_filter(self.gray, kernel_size=5),
            dip.median_filter(self.gray, size=5),
        )

    def test_median_filter_rejects_even_kernel(self):
        with self.assertRaises(ValueError):
            dip.median_filter(self.gray, kernel_size=4)

    def test_histogram_equalization_matches_opencv(self):
        ours = dip.histogram_equalization(self.gray)
        ref = cv2.equalizeHist(self.gray)
        np.testing.assert_array_equal(ours, ref)

    def test_histogram_equalization_preserves_float_range(self):
        image = self.gray.astype(np.float64) / 255.0
        result = dip.histogram_equalization(image)
        self.assertEqual(result.dtype, np.float64)
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_sobel_edge_detection_matches_opencv(self):
        ref_x = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
        ref_y = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
        ref_mag = np.sqrt(ref_x ** 2 + ref_y ** 2)

        raw = dip.sobel_edge_detection(self.gray, normalize=False)
        self.assertEqual(raw.dtype, np.float64)
        self.assertLessEqual(np.abs(raw - ref_mag).max(), 1)

        normalized = dip.sobel_edge_detection(self.gray, normalize=True)
        expected = np.clip(np.rint(ref_mag / ref_mag.max() * 255), 0, 255)
        self.assertEqual(normalized.dtype, np.uint8)
        self.assertLessEqual(
            np.abs(normalized.astype(int) - expected.astype(int)).max(), 1
        )

    def test_sobel_edge_detection_returns_gradients(self):
        gx, gy, magnitude = dip.sobel_edge_detection(
            self.gray, return_gradients=True
        )
        self.assertEqual(gx.dtype, np.float64)
        self.assertEqual(gy.dtype, np.float64)
        self.assertEqual(magnitude.dtype, np.uint8)
        self.assertEqual(magnitude.shape, self.gray.shape)

    def test_erosion_and_dilation_match_opencv(self):
        kernel = np.ones((3, 3), np.uint8)
        ours_erode = dip.erosion(self.gray, kernel_size=3)
        ours_dilate = dip.dilation(self.gray, kernel_size=3)
        ref_erode = cv2.erode(
            self.gray, kernel, borderType=cv2.BORDER_REPLICATE
        )
        ref_dilate = cv2.dilate(
            self.gray, kernel, borderType=cv2.BORDER_REPLICATE
        )
        np.testing.assert_array_equal(ours_erode, ref_erode)
        np.testing.assert_array_equal(ours_dilate, ref_dilate)

    def test_erosion_dilation_aliases(self):
        np.testing.assert_array_equal(
            dip.erode(self.gray, 3), dip.erosion(self.gray, kernel_size=3)
        )
        np.testing.assert_array_equal(
            dip.dilate(self.gray, 3), dip.dilation(self.gray, kernel_size=3)
        )

    def test_morphology_preserves_float_and_bool_dtype(self):
        image = self.gray.astype(np.float64) / 255.0
        self.assertEqual(dip.erosion(image, 3).dtype, np.float64)
        self.assertEqual(dip.dilation(image, 3).dtype, np.float64)

        mask = self.gray > 128
        result = dip.dilation(mask, 3)
        self.assertEqual(result.dtype, np.bool_)
        self.assertEqual(result.shape, mask.shape)

    def test_even_morphology_kernel_is_supported(self):
        result = dip.erosion(self.gray, kernel_size=4)
        self.assertEqual(result.shape, self.gray.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_color_convolution_preserves_shape(self):
        result = dip.convolution(self.color, self.kernel)
        self.assertEqual(result.shape, self.color.shape)
        self.assertEqual(result.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()
