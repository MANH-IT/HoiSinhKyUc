import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if np is not None:
    from src.inpaint_manual import diffusion_inpaint, exemplar_inpaint, fmm_inpaint
    from src.inpainting import detect_defects, inpaint
    from src.pipeline import PipelineConfig, restore_array
    from scripts.generate_defect_dataset import make_sample


def _masked_psnr(original, result, mask):
    difference = result[mask].astype(np.float64) - original[mask].astype(np.float64)
    mse = float(np.mean(difference * difference))
    if mse <= 0.0:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def _iou(first, second):
    left = first > 0
    right = second > 0
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


@unittest.skipIf(np is None, "NumPy chua duoc cai dat")
class InpaintManualTests(unittest.TestCase):
    def setUp(self):
        height, width = 96, 96
        grid_y, grid_x = np.indices((height, width))
        self.mask = (np.abs(grid_x - width // 2) <= 1).astype(np.uint8) * 255
        self.images = {
            "gradient": np.where(
                grid_x < width // 2,
                30 + 100 * grid_x / (width / 2),
                180 + 60 * (grid_x - width / 2) / (width / 2),
            ).astype(np.uint8),
            "line": np.where(grid_x < width // 2, 40, 210).astype(np.uint8),
            "checker": (((grid_x // 12 + grid_y // 12) % 2) * 180 + 40).astype(np.uint8),
        }

    @unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
    def test_fmm_psnr_against_diffusion_and_telea(self):
        for name, image in self.images.items():
            with self.subTest(pattern=name):
                fmm = fmm_inpaint(image, self.mask)
                diffusion = diffusion_inpaint(image, self.mask)
                telea = cv2.inpaint(image, self.mask, 3, cv2.INPAINT_TELEA)

                fmm_psnr = _masked_psnr(image, fmm, self.mask > 0)
                diffusion_psnr = _masked_psnr(image, diffusion, self.mask > 0)
                telea_psnr = _masked_psnr(image, telea, self.mask > 0)

                self.assertGreaterEqual(fmm_psnr, diffusion_psnr)
                self.assertLessEqual(abs(fmm_psnr - telea_psnr), 2.0)

    def test_empty_mask_preserves_image(self):
        empty = np.zeros(self.mask.shape, dtype=np.uint8)
        color = np.dstack([self.images["line"]] * 3)
        for function in (fmm_inpaint, exemplar_inpaint, diffusion_inpaint):
            with self.subTest(function=function.__name__):
                self.assertTrue(np.array_equal(function(color, empty), color))

    def test_invalid_mask_shape_raises(self):
        for function in (fmm_inpaint, exemplar_inpaint, diffusion_inpaint):
            with self.subTest(function=function.__name__):
                with self.assertRaises(ValueError):
                    function(self.images["line"], np.zeros((5, 5), dtype=np.uint8))

    def test_color_shape_and_dtype(self):
        color = np.dstack([self.images["checker"]] * 3)
        for method in ("fmm_manual", "exemplar", "diffusion"):
            with self.subTest(method=method):
                result = inpaint(color, self.mask, radius=3, method=method)
                self.assertEqual(result.shape, color.shape)
                self.assertEqual(result.dtype, np.uint8)

    @unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
    def test_manual_detection_matches_opencv_on_synthetic_defects(self):
        parameters = dict(
            dark_threshold=60,
            light_threshold=245,
            dilate=1,
            include_scratches=True,
            min_area=3,
            max_area=300,
            sensitivity=1.0,
            contrast_k=2.5,
            local_contrast=False,
        )
        for index in range(5):
            with self.subTest(sample=index):
                image, _ = make_sample(index, 42)
                opencv_mask = detect_defects(image, **parameters)
                manual_mask = detect_defects(
                    image, implementation="manual", **parameters
                )
                self.assertGreaterEqual(_iou(manual_mask, opencv_mask), 0.9)

    @unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
    def test_no_ai_config_uses_manual_backend(self):
        config = PipelineConfig(
            clahe=0.0,
            sharpen=0.0,
            sharpen_threshold=0.0,
            white_balance=0.0,
            upscale=1,
            no_ai=True,
            face_restore=True,
            colorize=True,
            use_ai_upscale=True,
        )
        self.assertEqual(config.dip_backend, "manual")
        self.assertEqual(config.inpaint_method, "fmm_manual")
        self.assertFalse(config.face_restore)
        self.assertFalse(config.colorize)
        self.assertFalse(config.use_ai_upscale)

        image = np.full((40, 40, 3), 150, dtype=np.uint8)
        image[10:30, 20] = 20
        result = restore_array(
            image,
            config,
            inpaint_mask=np.where(image[:, :, 0] < 60, 255, 0).astype(np.uint8),
        )
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
