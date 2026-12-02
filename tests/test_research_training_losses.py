import unittest

import numpy as np

from research.models.hkr_net.core import Parameter, Tensor
from research.training.config import LossConfig
from research.training.losses import (
    l1_loss,
    mask_aware_reconstruction_loss,
    mse_loss,
    normalize_mask,
    reconstruction_loss,
)


def numeric_gradient(loss_fn, parameter, index, epsilon=1e-3):
    original = parameter.data.flat[index]
    parameter.data.flat[index] = original + epsilon
    plus = float(loss_fn().data)
    parameter.data.flat[index] = original - epsilon
    minus = float(loss_fn().data)
    parameter.data.flat[index] = original
    return (plus - minus) / (2.0 * epsilon)


class LossValueTests(unittest.TestCase):
    def test_l1_and_mse_known_values(self):
        prediction = Tensor(np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32))
        target = np.array([[[[0.0, 2.0], [6.0, 8.0]]]], dtype=np.float32)
        self.assertAlmostEqual(float(l1_loss(prediction, target).data), 2.0)
        self.assertAlmostEqual(float(mse_loss(prediction, target).data), 6.5)

    def test_combined_reconstruction_uses_both_weights(self):
        prediction = Tensor(np.array([[[[1.0, 2.0]]]], dtype=np.float32))
        target = np.array([[[[0.0, 0.0]]]], dtype=np.float32)
        loss = reconstruction_loss(prediction, target, l1_weight=0.5, mse_weight=0.25)
        self.assertAlmostEqual(float(loss.data), 0.5 * 1.5 + 0.25 * 2.5)

    def test_invalid_shapes_and_non_finite_values_rejected(self):
        prediction = Tensor(np.zeros((1, 3, 4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            l1_loss(prediction, np.zeros((1, 3, 3, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            mse_loss(prediction, np.full((1, 3, 4, 4), np.nan, dtype=np.float32))
        with self.assertRaises(TypeError):
            l1_loss(np.zeros((1, 3, 4, 4), dtype=np.float32), prediction)

    def test_zero_weights_rejected(self):
        prediction = Tensor(np.zeros((1, 3, 4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            reconstruction_loss(prediction, prediction.data, l1_weight=0.0, mse_weight=0.0)


class LossGradientTests(unittest.TestCase):
    def test_l1_gradient_matches_numeric(self):
        parameter = Parameter(np.array([[[[0.4, -0.7]]]], dtype=np.float32))
        target = np.array([[[[0.1, 0.2]]]], dtype=np.float32)
        loss = l1_loss(parameter, target)
        loss.backward()
        index = 0
        analytic = float(parameter.grad.flat[index])
        numeric = numeric_gradient(lambda: l1_loss(parameter, target), parameter, index)
        self.assertAlmostEqual(analytic, numeric, delta=1e-3)

    def test_mse_gradient_matches_numeric(self):
        parameter = Parameter(np.array([[[[0.4, -0.7]]]], dtype=np.float32))
        target = np.array([[[[0.1, 0.2]]]], dtype=np.float32)
        loss = mse_loss(parameter, target)
        loss.backward()
        index = 1
        analytic = float(parameter.grad.flat[index])
        numeric = numeric_gradient(lambda: mse_loss(parameter, target), parameter, index)
        self.assertAlmostEqual(analytic, numeric, delta=1e-3)

    def test_gradient_is_finite_at_zero_difference(self):
        prediction = Parameter(np.zeros((1, 3, 4, 4), dtype=np.float32))
        loss = mse_loss(prediction, np.zeros((1, 3, 4, 4), dtype=np.float32))
        loss.backward()
        self.assertTrue(np.isfinite(prediction.grad).all())
        self.assertTrue(np.all(prediction.grad == 0.0))


class MaskAwareLossTests(unittest.TestCase):
    def setUp(self):
        self.prediction_data = np.array(
            [[[[0.2, 0.4, 0.6], [0.8, 1.0, 0.0]]]], dtype=np.float32
        )
        self.target = np.array(
            [[[[0.0, 0.4, 0.9], [0.8, 0.5, 0.0]]]], dtype=np.float32
        )
        self.mask = np.array([[[[0, 255, 255], [0, 0, 0]]]], dtype=np.uint8)

    def test_mask_normalisation_matches_phase2_convention(self):
        normalised = normalize_mask(self.mask, self.prediction_data.shape)
        self.assertEqual(normalised.dtype, np.float32)
        np.testing.assert_array_equal(normalised[0, 0], self.mask[0, 0] / 255.0)

    def test_masked_loss_ignores_intact_region_when_beta_zero(self):
        parameter = Parameter(self.prediction_data.copy())
        loss = mask_aware_reconstruction_loss(
            parameter, self.target, self.mask, masked_weight=1.0, unmasked_weight=0.0
        )
        loss.backward()
        self.assertEqual(loss.masked_count, 2)
        self.assertEqual(loss.unmasked_count, 4)
        self.assertTrue(np.all(parameter.grad[0, :, 1, :] == 0.0))
        self.assertEqual(float(parameter.grad[0, 0, 0, 0]), 0.0)
        self.assertTrue(np.any(parameter.grad[0, :, 0, 1:] != 0.0))
        self.assertTrue(np.isfinite(parameter.grad).all())

    def test_unmasked_term_uses_complement(self):
        parameter = Parameter(self.prediction_data.copy())
        loss = mask_aware_reconstruction_loss(
            parameter, self.target, self.mask, masked_weight=0.0, unmasked_weight=1.0
        )
        loss.backward()
        self.assertTrue(np.any(parameter.grad[0, :, 1, :] != 0.0))
        self.assertTrue(np.all(parameter.grad[0, :, 0, 1:] == 0.0))

    def test_all_zero_and_all_one_masks_do_not_produce_constant_loss(self):
        for value in (0, 255):
            mask = np.full((1, 1, 2, 3), value, dtype=np.uint8)
            parameter = Parameter(self.prediction_data.copy())
            loss = mask_aware_reconstruction_loss(
                parameter, self.target, mask, masked_weight=1.0, unmasked_weight=1.0
            )
            loss.backward()
            self.assertGreater(float(loss.data), 0.0)
            self.assertTrue(np.any(parameter.grad != 0.0))
            self.assertTrue(np.isfinite(parameter.grad).all())
            if value == 0:
                self.assertTrue(loss.mask_fallback["masked_empty"])
            else:
                self.assertTrue(loss.mask_fallback["unmasked_empty"])

    def test_mask_aware_gradient_matches_numeric(self):
        parameter = Parameter(self.prediction_data.copy())
        loss_fn = lambda: mask_aware_reconstruction_loss(
            parameter, self.target, self.mask, masked_weight=1.3, unmasked_weight=0.4
        )
        loss = loss_fn()
        loss.backward()
        analytic = float(parameter.grad[0, 0, 0, 1])
        numeric = numeric_gradient(loss_fn, parameter, 1)
        self.assertAlmostEqual(analytic, numeric, delta=2e-3)

    def test_rgb_batch_mask_is_broadcast_across_channels(self):
        prediction = Parameter(np.full((2, 3, 4, 4), 0.25, dtype=np.float32))
        target = np.zeros((2, 3, 4, 4), dtype=np.float32)
        mask = np.zeros((2, 1, 4, 4), dtype=np.uint8)
        mask[:, :, :2, :] = 255
        loss = mask_aware_reconstruction_loss(
            prediction, target, mask, masked_weight=1.0, unmasked_weight=0.0
        )
        loss.backward()
        self.assertEqual(loss.masked_count, 2 * 3 * 2 * 4)
        self.assertEqual(loss.unmasked_count, 2 * 3 * 2 * 4)
        self.assertTrue(np.isfinite(prediction.grad).all())
        self.assertTrue(np.all(prediction.grad[:, :, :2, :] > 0.0))
        self.assertTrue(np.all(prediction.grad[:, :, 2:, :] == 0.0))

    def test_invalid_mask_rejected(self):
        parameter = Parameter(self.prediction_data.copy())
        with self.assertRaises(ValueError):
            mask_aware_reconstruction_loss(
                parameter, self.target, np.zeros((1, 1, 2, 2), dtype=np.uint8)
            )
        with self.assertRaises(ValueError):
            normalize_mask(np.full((1, 1, 2, 3), 300, dtype=np.int32), parameter.shape)
        with self.assertRaises(ValueError):
            LossConfig(masked_weight=0.0, unmasked_weight=0.0)


if __name__ == "__main__":
    unittest.main()
