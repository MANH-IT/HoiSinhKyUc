import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.inpainting import (
        apply_brush,
        compute_defect_metrics,
        detect_defects,
        detect_defects_detail,
        is_empty_mask,
        mask_statistics,
        merge_masks,
        normalize_mask,
        segmentation_metrics,
        defect_metrics,
        defect_detection_metrics,
        mask_metrics,
    )
    from src.inpainting import defect_metrics, defect_detection_metrics, mask_metrics


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class DefectDetectionTests(unittest.TestCase):
    def _scratch_image(self):
        image = np.full((64, 80, 3), 150, dtype=np.uint8)
        cv2.line(image, (8, 20), (70, 24), (25, 25, 25), 1)
        ground_truth = np.zeros((64, 80), dtype=np.uint8)
        cv2.line(ground_truth, (8, 20), (70, 24), 255, 1)
        return image, ground_truth

    def _dust_image(self):
        image = np.full((64, 80, 3), 150, dtype=np.uint8)
        cv2.circle(image, (24, 30), 2, (245, 245, 245), -1)
        cv2.circle(image, (56, 48), 2, (20, 20, 20), -1)
        ground_truth = np.zeros((64, 80), dtype=np.uint8)
        cv2.circle(ground_truth, (24, 30), 2, 255, -1)
        cv2.circle(ground_truth, (56, 48), 2, 255, -1)
        return image, ground_truth

    def test_clean_image_has_no_defects(self):
        image = np.full((48, 64, 3), 128, dtype=np.uint8)
        mask = detect_defects(image, dilate=0)
        self.assertTrue(is_empty_mask(mask))
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)

    def test_synthetic_scratch_recall_and_f1(self):
        image, truth = self._scratch_image()
        mask = detect_defects(image, dilate=0)
        metrics = segmentation_metrics(mask, truth)
        self.assertGreaterEqual(metrics["recall"], 0.95)
        self.assertGreaterEqual(metrics["f1"], 0.90)
        self.assertGreater(metrics["precision"], 0.0)

    def test_synthetic_dust_detection(self):
        image, truth = self._dust_image()
        mask = detect_defects(image, dilate=0)
        metrics = segmentation_metrics(mask, truth)
        self.assertGreaterEqual(metrics["recall"], 0.8)
        self.assertGreater(metrics["tp"], 0)

    def test_natural_dark_region_is_filtered(self):
        image = np.full((96, 96, 3), 150, dtype=np.uint8)
        cv2.ellipse(image, (48, 48), (20, 14), 0, 0, 360, (40, 40, 40), -1)
        mask = detect_defects(image, dilate=0)
        self.assertLess((mask > 0).sum(), 50)

    def test_grayscale_input(self):
        image = np.full((40, 50), 128, dtype=np.uint8)
        image[10:12, 5:45] = 20
        mask = detect_defects(image, dilate=0)
        self.assertEqual(mask.shape, image.shape)
        self.assertGreater(int(mask.sum()), 0)

    def test_rgb_and_grayscale_same_shape(self):
        rgb = np.full((40, 50, 3), 128, dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        rgb_mask = detect_defects(rgb, dilate=0)
        gray_mask = detect_defects(gray, dilate=0)
        self.assertEqual(rgb_mask.shape, gray_mask.shape)

    def test_empty_mask(self):
        empty = np.zeros((20, 30), dtype=np.uint8)
        self.assertTrue(is_empty_mask(empty))
        stats = mask_statistics(empty)
        self.assertTrue(stats["is_empty"])
        self.assertEqual(stats["defect_pixels"], 0)

    def test_full_mask(self):
        full = np.full((20, 30), 255, dtype=np.uint8)
        stats = mask_statistics(full)
        self.assertFalse(stats["is_empty"])
        self.assertEqual(stats["defect_pixels"], 20 * 30)

    def test_wrong_size_mask_raises(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        mask = np.zeros((10, 15), dtype=np.uint8)
        with self.assertRaises(ValueError):
            normalize_mask(mask, image.shape)

    def test_confidence_and_components(self):
        image, _ = self._scratch_image()
        details = detect_defects_detail(image, dilate=0)
        self.assertIn("mask", details)
        self.assertIn("confidence_map", details)
        self.assertIn("components", details)
        self.assertIn("stats", details)
        self.assertIn("parameters", details)
        self.assertEqual(
            details["confidence_map"].shape,
            image.shape[:2],
        )
        self.assertGreater(len(details["components"]), 0)
        component = details["components"][0]
        for key in (
            "area",
            "bbox",
            "aspect_ratio",
            "extent",
            "solidity",
            "local_contrast",
            "kind",
            "confidence",
        ):
            self.assertIn(key, component)

    def test_protected_mask_removes_region(self):
        image, truth = self._scratch_image()
        protected = np.zeros(image.shape[:2], dtype=np.uint8)
        protected[:, 20:40] = 255
        mask = detect_defects(image, dilate=0, protected_mask=protected)
        self.assertEqual(int(np.count_nonzero(mask & protected)), 0)

    def test_segmentation_metrics_perfect(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:5, 3:7] = 255
        metrics = segmentation_metrics(mask, mask.copy())
        self.assertEqual(metrics["tp"], 12)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["iou"], 1.0)

    def test_segmentation_metrics_empty_prediction(self):
        truth = np.zeros((8, 8), dtype=np.uint8)
        truth[2, 2] = 255
        prediction = np.zeros((8, 8), dtype=np.uint8)
        metrics = segmentation_metrics(prediction, truth)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["fn"], 1)
        self.assertAlmostEqual(metrics["recall"], 0.0)

    def test_mask_shape_mismatch_raises(self):
        pred = np.zeros((8, 8), dtype=np.uint8)
        truth = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            segmentation_metrics(pred, truth)

    def test_merge_and_brush(self):
        base = np.zeros((16, 16), dtype=np.uint8)
        base[4:8, 4:8] = 255
        edit = np.zeros((16, 16), dtype=np.uint8)
        edit[10:12, 10:12] = 255
        merged = merge_masks(base, edit, mode="add")
        self.assertGreater(int(merged.sum()), int(base.sum()))
        erased = apply_brush(merged.copy(), [(11, 11)], radius=2, mode="erase")
        self.assertLess(int(erased.sum()), int(merged.sum()))
        drawn = apply_brush(
            np.zeros((16, 16), dtype=np.uint8),
            [(1, 1), (2, 2)],
            radius=1,
            mode="add",
        )
        self.assertGreater(int(drawn.sum()), 0)

    def test_metric_aliases(self):
        mask = np.zeros((6, 6), dtype=np.uint8)
        self.assertEqual(
            segmentation_metrics(mask, mask)["f1"],
            compute_defect_metrics(mask, mask)["f1"],
        )


if __name__ == "__main__":
    unittest.main()
