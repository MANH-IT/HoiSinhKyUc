import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.pipeline import PipelineConfig, restore_array


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.image = rng.integers(
            0,
            256,
            size=(40, 50, 3),
            dtype=np.uint8,
        )

    def test_restore_array_cpu(self):
        result = restore_array(
            self.image,
            PipelineConfig(clahe=0.0, upscale=2, sharpen=0.2),
        )
        self.assertEqual(result.shape[:2], (80, 100))

    def test_restore_array_with_mask_array(self):
        mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
        mask[5:15, 5:15] = 255
        result = restore_array(
            self.image,
            PipelineConfig(clahe=0.0),
            inpaint_mask=mask,
        )
        self.assertEqual(result.shape, self.image.shape)

    def test_invalid_colorize_engine_raises(self):
        with self.assertRaises(ValueError):
            restore_array(
                self.image,
                PipelineConfig(
                    clahe=0.0,
                    colorize=True,
                    colorize_engine="khong_hop_le",
                ),
            )


class ConditionalPipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.image = rng.integers(
            0,
            256,
            size=(40, 50, 3),
            dtype=np.uint8,
        )

    def test_restore_array_default_returns_array(self):
        result = restore_array(self.image, PipelineConfig(clahe=0.0))
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, self.image.shape)

    def test_restore_array_return_stages(self):
        stages = restore_array(
            self.image,
            PipelineConfig(clahe=0.0, sharpen=0.0),
            return_stages=True,
        )
        self.assertIsInstance(stages, dict)
        for key in ("input", "preprocessed", "finished"):
            self.assertIn(key, stages)
        self.assertEqual(stages["finished"].shape, self.image.shape)

    def test_conditional_pipeline(self):
        result = restore_array(
            self.image,
            PipelineConfig(clahe=0.0, conditional=True),
            conditional=True,
        )
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, self.image.shape)

    def test_conditional_stages_include_condition_info(self):
        stages = restore_array(
            self.image,
            PipelineConfig(clahe=0.0, conditional=True),
            return_stages=True,
            conditional=True,
        )
        self.assertIn("condition_info", stages)
        for key in ("brightness", "contrast", "sharpness", "noise", "defect_ratio"):
            self.assertIn(key, stages["condition_info"])


if __name__ == "__main__":
    unittest.main()
