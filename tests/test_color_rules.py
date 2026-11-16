import json
import tempfile
from pathlib import Path

import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from src.color_rules import (
        PRESETS,
        adjust_region_hsv,
        apply_color_rules,
        apply_preset,
        load_rules,
        preset_names,
        preset_rule,
        recolor_region,
    )
    from src.pipeline import PipelineConfig, restore_array


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class ColorRulesTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((32, 40, 3), 120, dtype=np.uint8)
        self.image[:, :, 1] = 130
        self.image[:, :, 2] = 110
        self.mask = np.zeros((32, 40), dtype=np.uint8)
        self.mask[8:24, 10:30] = 255

    def test_adjust_region_preserves_shape_and_dtype(self):
        result = adjust_region_hsv(
            self.image,
            self.mask,
            hue_shift=15,
            saturation=1.2,
            value=1.1,
        )
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_adjust_region_zero_change_returns_copy(self):
        result = adjust_region_hsv(self.image, self.mask)
        self.assertTrue(np.array_equal(result, self.image))

    def test_adjust_region_changes_masked_pixels(self):
        result = adjust_region_hsv(
            self.image,
            self.mask,
            hue_shift=30,
        )
        region = self.mask > 0
        self.assertFalse(
            np.array_equal(
                result[region],
                self.image[region],
            )
        )
        outside = self.mask == 0
        self.assertTrue(
            np.array_equal(
                result[outside],
                self.image[outside],
            )
        )

    def test_recolor_region_moves_toward_target(self):
        target = [45, 120, 100]
        result = recolor_region(
            self.image,
            self.mask,
            target,
            strength=0.8,
        )
        hsv_before = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        hsv_after = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
        region = self.mask > 0
        before_mean = hsv_before[:, :, 0][region].mean()
        after_mean = hsv_after[:, :, 0][region].mean()
        self.assertNotEqual(before_mean, after_mean)

    def test_recolor_region_keeps_luminance(self):
        target = [45, 120, 100]
        result = recolor_region(
            self.image,
            self.mask,
            target,
            strength=0.8,
        )
        v_before = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)[:, :, 2]
        v_after = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)[:, :, 2]
        region = self.mask > 0
        max_delta = np.abs(
            v_before[region].astype(np.int16)
            - v_after[region].astype(np.int16)
        ).max()
        self.assertLessEqual(max_delta, 1)

    def test_apply_color_rules_none_returns_copy(self):
        result = apply_color_rules(self.image, None)
        self.assertTrue(np.array_equal(result, self.image))
        self.assertIsNot(result, self.image)

    def test_apply_color_rules_list(self):
        rules = [
            {
                "mask": self.mask,
                "hue_shift": 20,
                "saturation": 1.1,
            }
        ]
        result = apply_color_rules(self.image, rules)
        self.assertEqual(result.shape, self.image.shape)

    def test_load_rules_from_file(self):
        rules = [{"mask": None, "hue_shift": 10}]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rules.json"
            path.write_text(json.dumps({"rules": rules}), encoding="utf-8")
            loaded = load_rules(path)
            self.assertEqual(loaded, rules)

    def test_load_rules_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_rules("/tmp/khong_ton_tai_rules.json")

    def test_apply_preset(self):
        result = apply_preset(self.image, self.mask, "olive_uniform")
        self.assertEqual(result.shape, self.image.shape)

    def test_apply_preset_unknown_raises(self):
        with self.assertRaises(ValueError):
            apply_preset(self.image, self.mask, "khong_ton_tai")

    def test_pipeline_color_rules(self):
        rules = [{"mask": None, "hue_shift": 12}]
        result = restore_array(
            self.image,
            PipelineConfig(clahe=0.0, color_rules=rules),
        )
        self.assertEqual(result.shape, self.image.shape)

    def test_presets_keys(self):
        self.assertIn("olive_uniform", PRESETS)
        self.assertIn("khaki_uniform", PRESETS)
        self.assertIn("navy_uniform", PRESETS)
        self.assertIn("border_guard_green", PRESETS)
        self.assertIn("coast_guard_blue", PRESETS)
        self.assertIn("air_force_blue", PRESETS)
        self.assertIn("militia_brown", PRESETS)
        self.assertIn("police_green", PRESETS)

    def test_presets_are_well_formed(self):
        for name in preset_names():
            preset = PRESETS[name]
            self.assertIn("label", preset)
            self.assertTrue(preset["label"])
            self.assertEqual(len(preset["target_color"]), 3)
            self.assertGreaterEqual(preset["strength"], 0.0)
            self.assertLessEqual(preset["strength"], 1.0)

    def test_preset_rule_structure(self):
        rule = preset_rule("border_guard_green", mask=self.mask)
        self.assertEqual(rule["mask"].shape, self.mask.shape)
        self.assertEqual(len(rule["target_color"]), 3)
        self.assertAlmostEqual(
            rule["strength"],
            PRESETS["border_guard_green"]["strength"],
        )

    def test_preset_rule_strength_override(self):
        rule = preset_rule("navy_uniform", strength=0.9)
        self.assertAlmostEqual(rule["strength"], 0.9)

    def test_preset_rule_unknown_raises(self):
        with self.assertRaises(ValueError):
            preset_rule("khong_ton_tai")

    def test_apply_preset_strength_override(self):
        result = apply_preset(
            self.image,
            self.mask,
            "air_force_blue",
            strength=0.9,
        )
        self.assertEqual(result.shape, self.image.shape)


if __name__ == "__main__":
    unittest.main()
