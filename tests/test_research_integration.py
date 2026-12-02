import unittest
from pathlib import Path

import numpy as np

from research.dip.bilateral import bilateral_filter
from research.dip.color import rgb_to_gray
from research.dip.gamma import gamma_correct
from research.dip.noise import estimate_noise
from research.dip.sharpen import unsharp_mask


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(67)

    def test_research_modules_do_not_depend_on_opencv_or_torch(self):
        source_dir = Path(__file__).resolve().parents[1] / "research" / "dip"
        sources = "\n".join(
            path.read_text(encoding="utf-8")
            for path in source_dir.glob("*.py")
        )
        self.assertNotIn("cv2", sources)
        self.assertNotIn("torch", sources)

    def test_classical_chain_runs_without_pretrained_weights(self):
        color = self.rng.integers(
            0,
            256,
            size=(48, 64, 3),
            dtype=np.uint8,
        )
        gray = rgb_to_gray(color)
        denoised = bilateral_filter(gray, radius=2)
        corrected = gamma_correct(denoised, gamma=0.9)
        sharpened = unsharp_mask(corrected, strength=0.6, sigma=1.2)
        noise = estimate_noise(sharpened)

        self.assertEqual(sharpened.shape, gray.shape)
        self.assertEqual(sharpened.dtype, np.uint8)
        self.assertEqual(gray.dtype, np.uint8)
        self.assertTrue(np.isfinite(noise))
        self.assertGreaterEqual(noise, 0.0)

    def test_float_chain_stays_normalized(self):
        color = self.rng.random((32, 40, 3), dtype=np.float64)
        gray = rgb_to_gray(color)
        denoised = bilateral_filter(gray, radius=1)
        sharpened = unsharp_mask(denoised, strength=0.5)
        self.assertEqual(sharpened.dtype, np.float64)
        self.assertTrue(np.all(sharpened >= 0.0))
        self.assertTrue(np.all(sharpened <= 1.0))


if __name__ == "__main__":
    unittest.main()
