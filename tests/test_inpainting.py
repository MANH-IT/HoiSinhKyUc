import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.inpainting import (
        detect_defects,
        detect_scratches,
        dilate_mask,
        inpaint,
        mask_from_dark_defects,
        mask_from_light_defects,
    )
    from src.pipeline import PipelineConfig, restore_array


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class InpaintingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((40, 50, 3), 128, dtype=np.uint8)
        # Add a dark scratch and a bright spot.
        self.image[10:12, 5:45, :] = 20
        self.image[25:30, 20:25, :] = 245

    def test_dilate_mask(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[3, 3] = 255
        dilated = dilate_mask(mask, iterations=1, kernel_size=3)
        self.assertGreater(int(dilated.sum()), int(mask.sum()))

    def test_mask_from_dark_defects(self):
        mask = mask_from_dark_defects(self.image, threshold=35)
        self.assertEqual(mask.shape, self.image.shape[:2])
        self.assertGreater(int(mask.sum()), 0)

    def test_mask_from_light_defects(self):
        mask = mask_from_light_defects(self.image, threshold=240)
        self.assertEqual(mask.shape, self.image.shape[:2])
        self.assertGreater(int(mask.sum()), 0)

    def test_detect_scratches(self):
        mask = detect_scratches(self.image)
        self.assertEqual(mask.shape, self.image.shape[:2])
        self.assertGreater(int(mask.sum()), 0)

    def test_detect_defects_combines(self):
        mask = detect_defects(
            self.image,
            dark_threshold=35,
            light_threshold=235,
            dilate=1,
        )
        self.assertEqual(mask.shape, self.image.shape[:2])
        self.assertGreater(int(mask.sum()), 0)

    def test_detect_defects_min_area_filters(self):
        tiny = np.zeros((40, 50), dtype=np.uint8)
        tiny[5, 5] = 255
        # Should not crash; returns array.
        mask = detect_defects(
            self.image,
            dark_threshold=35,
            light_threshold=235,
            min_area=1000,
        )
        self.assertEqual(mask.shape, self.image.shape[:2])

    def test_inpaint_with_detected_mask(self):
        mask = detect_defects(self.image)
        result = inpaint(self.image, mask, radius=3)
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_pipeline_auto_inpaint(self):
        result = restore_array(
            self.image,
            PipelineConfig(
                clahe=0.0,
                auto_inpaint=True,
                sharpen=0.0,
                sharpen_threshold=0.0,
                chroma_smooth=0.0,
                white_balance=0.0,
                upscale=1,
            ),
        )
        self.assertEqual(result.shape, self.image.shape)

    def test_pipeline_auto_inpaint_no_defects(self):
        flat = np.full((20, 20, 3), 128, dtype=np.uint8)
        result = restore_array(
            flat,
            PipelineConfig(
                clahe=0.0,
                auto_inpaint=True,
                sharpen=0.0,
                sharpen_threshold=0.0,
                chroma_smooth=0.0,
                white_balance=0.0,
                upscale=1,
            ),
        )
        self.assertEqual(result.shape, flat.shape)


if __name__ == "__main__":
    unittest.main()
