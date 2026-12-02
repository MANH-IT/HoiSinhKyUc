import unittest

import numpy as np

from research.models.hkr_net import HKRNet, HKRNetConfig, Tensor, count_parameters, model_summary


class HKRNetConfigurationTests(unittest.TestCase):
    def test_default_config_is_small_and_cpu_friendly(self):
        config = HKRNetConfig()
        self.assertEqual(config.input_channels, 3)
        self.assertEqual(config.output_channels, 3)
        self.assertEqual(config.levels, 2)
        self.assertTrue(config.use_attention)
        self.assertFalse(config.mask_aware)

    def test_config_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            HKRNetConfig(base_channels=0)
        with self.assertRaises(ValueError):
            HKRNetConfig(levels=-1)
        with self.assertRaises(ValueError):
            HKRNetConfig(encoder_blocks=(1,))
        with self.assertRaises(ValueError):
            HKRNetConfig(kernel_size=2)
        with self.assertRaises(ValueError):
            HKRNetConfig(residual_scale=0.0)

    def test_mask_aware_config_uses_four_input_channels(self):
        config = HKRNetConfig(mask_aware=True)
        self.assertEqual(config.input_channels, 4)


class HKRNetInitializationTests(unittest.TestCase):
    def test_same_seed_produces_same_parameters(self):
        first = HKRNet(HKRNetConfig(seed=17))
        second = HKRNet(HKRNetConfig(seed=17))
        first_params = [p.data for p in first.parameters()]
        second_params = [p.data for p in second.parameters()]
        self.assertEqual(len(first_params), len(second_params))
        for left, right in zip(first_params, second_params):
            np.testing.assert_array_equal(left, right)

    def test_different_seed_produces_different_parameters(self):
        first = HKRNet(HKRNetConfig(seed=17))
        second = HKRNet(HKRNetConfig(seed=18))
        first_params = [p.data for p in first.parameters()]
        second_params = [p.data for p in second.parameters()]
        self.assertTrue(
            any(not np.array_equal(left, right) for left, right in zip(first_params, second_params))
        )

    def test_parameter_count_is_stable(self):
        model = HKRNet(HKRNetConfig())
        self.assertGreater(count_parameters(model), 1000)
        self.assertLess(count_parameters(model), 500000)
        self.assertEqual(count_parameters(model), sum(p.data.size for p in model.parameters()))


class HKRNetForwardTests(unittest.TestCase):
    def setUp(self):
        self.model = HKRNet(HKRNetConfig())

    def test_forward_preserves_shape_range_and_dtype(self):
        image = Tensor(np.random.default_rng(1).random((1, 3, 32, 32)).astype(np.float32))
        result = self.model.forward(image)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result.data).all())
        self.assertGreaterEqual(float(result.data.min()), 0.0)
        self.assertLessEqual(float(result.data.max()), 1.0)

    def test_forward_supports_batch_and_different_sizes(self):
        for shape in ((2, 3, 32, 32), (1, 3, 24, 40), (1, 3, 16, 16)):
            with self.subTest(shape=shape):
                image = Tensor(np.random.default_rng(3).random(shape).astype(np.float32))
                result = self.model.forward(image)
                self.assertEqual(result.shape, shape)

    def test_forward_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            self.model.forward(np.zeros((3, 16, 16), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.model.forward(np.zeros((1, 1, 16, 16), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.model.forward(np.full((1, 3, 16, 16), np.nan, dtype=np.float32))

    def test_same_seed_model_has_same_forward_output(self):
        image = np.random.default_rng(5).random((1, 3, 24, 24)).astype(np.float32)
        first = HKRNet(HKRNetConfig(seed=99)).forward(image)
        second = HKRNet(HKRNetConfig(seed=99)).forward(image)
        np.testing.assert_array_equal(first.data, second.data)

    def test_mask_aware_forward_accepts_mask(self):
        model = HKRNet(HKRNetConfig(mask_aware=True, seed=4))
        image = np.random.default_rng(6).random((1, 3, 24, 24)).astype(np.float32)
        mask = np.zeros((1, 1, 24, 24), dtype=np.float32)
        mask[:, :, 8:12, 8:12] = 1.0
        result = model.forward(image, mask=mask)
        self.assertEqual(result.shape, image.shape)
        with self.assertRaises(ValueError):
            model.forward(image)
        with self.assertRaises(ValueError):
            model.forward(image, mask=np.zeros((1, 3, 24, 24), dtype=np.float32))

    def test_model_summary_reports_real_forward_statistics(self):
        summary = model_summary(self.model, input_shape=(1, 3, 32, 32))
        self.assertEqual(summary["input_shape"], (1, 3, 32, 32))
        self.assertEqual(summary["output_shape"], (1, 3, 32, 32))
        self.assertGreater(summary["estimated_flops"], 0)
        self.assertGreater(summary["estimated_memory_bytes"], 0)
        self.assertEqual(summary["engine"], "numpy-from-scratch")


class HKRNetGradientTests(unittest.TestCase):
    def setUp(self):
        self.config = HKRNetConfig(
            base_channels=4,
            levels=1,
            encoder_blocks=(0,),
            decoder_blocks=(0,),
            bottleneck_blocks=0,
            use_attention=False,
            residual_scale=0.1,
            seed=1,
        )
        self.image = np.random.default_rng(11).random((1, 3, 8, 8)).astype(np.float32)

    def _loss_value(self, model, image=None):
        source = self.image if image is None else image
        return float(model.forward(source).mean().data)

    def test_backward_fills_finite_gradients(self):
        model = HKRNet(self.config)
        loss = model.forward(self.image).mean()
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        for gradient in gradients:
            self.assertTrue(np.isfinite(gradient).all())
        self.assertTrue(any(np.any(np.abs(gradient) > 0.0) for gradient in gradients))

    def test_zero_grad_clears_accumulated_gradients(self):
        model = HKRNet(self.config)
        model.forward(self.image).mean().backward()
        self.assertTrue(any(np.any(np.abs(p.grad) > 0.0) for p in model.parameters()))
        model.zero_grad()
        self.assertTrue(all(np.all(p.grad == 0.0) for p in model.parameters()))

    def test_numerical_gradient_matches_backward(self):
        model = HKRNet(self.config)
        loss = model.forward(self.image).mean()
        loss.backward()
        parameter = model.parameters()[0]
        analytic = parameter.grad.copy()
        index = int(np.argmax(np.abs(analytic)))
        self.assertGreater(abs(float(analytic.flat[index])), 1e-8)
        original = parameter.data.copy()
        epsilon = 1e-2
        parameter.data.flat[index] = original.flat[index] + epsilon
        plus = self._loss_value(model)
        parameter.data.flat[index] = original.flat[index] - epsilon
        minus = self._loss_value(model)
        parameter.data[...] = original
        numeric = (plus - minus) / (2.0 * epsilon)
        self.assertAlmostEqual(float(analytic.flat[index]), numeric, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
