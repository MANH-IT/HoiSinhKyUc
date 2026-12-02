import unittest

import numpy as np

from research.training.patch_sampler import (
    PatchSampler,
    PatchSamplerError,
    collate_patches,
    to_nchw,
)


class ConversionTests(unittest.TestCase):
    def test_uint8_and_float_images_become_1chw_float32(self):
        image = np.arange(12, dtype=np.uint8).reshape(2, 6)
        result = to_nchw(image)
        self.assertEqual(result.shape, (1, 1, 2, 6))
        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(float(result[0, 0, 1, 5]), 11.0 / 255.0)

        rgb = np.zeros((2, 2, 3), np.float32)
        rgb[:, :, 0] = 0.5
        converted = to_nchw(rgb)
        self.assertEqual(converted.shape, (1, 3, 2, 2))
        self.assertAlmostEqual(float(converted[0, 0, 0, 0]), 0.5)

    def test_invalid_images_rejected(self):
        with self.assertRaises(PatchSamplerError):
            to_nchw(np.zeros((2, 2, 4), np.float32))
        with self.assertRaises(PatchSamplerError):
            to_nchw(np.full((2, 2, 3), np.nan, np.float32))
        with self.assertRaises(PatchSamplerError):
            to_nchw(np.full((2, 2, 3), -0.1, np.float32))
        with self.assertRaises(PatchSamplerError):
            to_nchw(np.full((2, 2, 3), 300, np.int32))

    def test_collate_requires_matching_shapes(self):
        first = np.zeros((1, 3, 4, 4), np.float32)
        second = np.ones((1, 3, 4, 4), np.float32)
        batch = collate_patches((first, second))
        self.assertEqual(batch.shape, (2, 3, 4, 4))
        with self.assertRaises(PatchSamplerError):
            collate_patches((first, np.zeros((1, 3, 3, 4), np.float32)))
        with self.assertRaises(PatchSamplerError):
            collate_patches(())


class PatchSamplerTests(unittest.TestCase):
    def setUp(self):
        self.lq = np.zeros((10, 12, 3), np.uint8)
        self.lq[:, :, 0] = np.arange(12, dtype=np.uint8)[None, :]
        self.gt = self.lq.copy()
        self.mask = np.zeros((10, 12), np.uint8)
        self.mask[2:6, 4:8] = 255
        self.sampler = PatchSampler(patch_size=4)

    def test_fixed_coordinates_are_centred_and_stable(self):
        self.assertEqual(self.sampler.coordinates(10, 12, fixed=True), (3, 4))
        self.assertEqual(self.sampler.coordinates(9, 11, fixed=True), (2, 3))

    def test_random_coordinates_are_reproducible_with_same_seed(self):
        first = [self.sampler.coordinates(10, 12, np.random.default_rng(7)) for _ in range(3)]
        second = [self.sampler.coordinates(10, 12, np.random.default_rng(7)) for _ in range(3)]
        self.assertEqual(first, second)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(PatchSamplerError):
            PatchSampler(patch_size=0)
        with self.assertRaises(PatchSamplerError):
            self.sampler.coordinates(3, 12, fixed=True)
        with self.assertRaises(PatchSamplerError):
            self.sampler.coordinates(10, 12)

    def test_triplet_is_aligned_and_mask_normalised(self):
        lq, gt, mask = self.sampler.sample(self.lq, self.gt, self.mask, fixed=True)
        self.assertEqual(lq.shape, (1, 3, 4, 4))
        self.assertEqual(gt.shape, lq.shape)
        self.assertEqual(mask.shape, (1, 1, 4, 4))
        np.testing.assert_array_equal(lq, gt)
        self.assertAlmostEqual(float(lq[0, 0, 0, 0]), float(self.lq[3, 4, 0]) / 255.0, delta=1e-7)
        expected_mask = self.mask[3:7, 4:8] / 255.0
        np.testing.assert_array_equal(mask[0, 0], expected_mask)

    def test_missing_mask_becomes_zero_patch(self):
        _, _, mask = self.sampler.sample(self.lq, self.gt, None, fixed=True)
        self.assertTrue(np.all(mask == 0.0))

    def test_misaligned_inputs_rejected(self):
        with self.assertRaises(PatchSamplerError):
            self.sampler.sample(self.lq, self.gt[:8], self.mask, fixed=True)
        with self.assertRaises(PatchSamplerError):
            self.sampler.sample(self.lq, self.gt, self.mask[:8], fixed=True)
        with self.assertRaises(PatchSamplerError):
            self.sampler.sample(self.lq, self.gt, np.zeros((10, 12, 3), np.uint8), fixed=True)


if __name__ == "__main__":
    unittest.main()
