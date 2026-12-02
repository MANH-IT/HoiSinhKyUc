import unittest

import numpy as np

from research.models.hkr_net.core import Parameter
from research.training.config import OptimizerConfig, TrainingConfig
from research.training.optimizers import (
    Adam,
    SGD,
    build_optimizer,
    clip_grad_norm,
)


class OptimiserUpdateTests(unittest.TestCase):
    def test_sgd_updates_every_parameter_with_known_formula(self):
        first = Parameter(np.array([[1.0, -2.0]], dtype=np.float32))
        second = Parameter(np.array([[0.5]], dtype=np.float32))
        first.grad = np.array([[0.4, -0.2]], dtype=np.float32)
        second.grad = np.array([[0.1]], dtype=np.float32)
        optimizer = SGD([first, second], OptimizerConfig(name="sgd", learning_rate=0.5))
        count = optimizer.step()
        self.assertEqual(count, 2)
        np.testing.assert_allclose(first.data, np.array([[0.8, -1.9]], dtype=np.float32), rtol=1e-6)
        np.testing.assert_allclose(second.data, np.array([[0.45]], dtype=np.float32), rtol=1e-6)

    def test_sgd_momentum_matches_manual_calculation(self):
        parameter = Parameter(np.array([1.0], dtype=np.float32))
        optimizer = SGD(
            [parameter], OptimizerConfig(name="sgd", learning_rate=0.1, momentum=0.9)
        )
        for gradient in (0.5, 0.2):
            parameter.grad = np.array([gradient], dtype=np.float32)
            optimizer.step()
        velocity = 0.0
        expected = 1.0
        for gradient in (0.5, 0.2):
            velocity = 0.9 * velocity + gradient
            expected -= 0.1 * velocity
        self.assertAlmostEqual(float(parameter.data[0]), expected, delta=1e-6)

    def test_adam_matches_manual_formula_for_two_steps(self):
        parameter = Parameter(np.array([0.0], dtype=np.float32))
        config = OptimizerConfig(name="adam", learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8)
        optimizer = Adam([parameter], config)
        gradients = (0.2, -0.3)
        expected = 0.0
        m = 0.0
        v = 0.0
        for step_index, gradient in enumerate(gradients, start=1):
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * gradient * gradient
            m_hat = m / (1.0 - 0.9 ** step_index)
            v_hat = v / (1.0 - 0.999 ** step_index)
            expected -= 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)
            parameter.grad = np.array([gradient], dtype=np.float32)
            optimizer.step()
        self.assertAlmostEqual(float(parameter.data[0]), expected, delta=1e-5)

    def test_optimizer_rejects_missing_non_finite_and_wrong_shape_gradients(self):
        parameter = Parameter(np.ones((2, 3), dtype=np.float32))
        optimizer = build_optimizer([parameter], OptimizerConfig(name="adam"))
        parameter.grad = None
        with self.assertRaises(ValueError):
            optimizer.step()
        parameter.grad = np.full((2, 3), np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            optimizer.step()
        parameter.grad = np.zeros((3, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            optimizer.step()


class OptimiserStateTests(unittest.TestCase):
    def test_state_round_trip_preserves_exact_parameters_on_resume(self):
        config = OptimizerConfig(name="adam", learning_rate=0.01)
        first = Parameter(np.array([[0.4, -0.1]], dtype=np.float32))
        second = Parameter(np.array([[0.2]], dtype=np.float32))
        optimizer = build_optimizer([first, second], config)
        first.grad = np.array([[0.3, -0.2]], dtype=np.float32)
        second.grad = np.array([[0.7]], dtype=np.float32)
        optimizer.step()
        snapshot = [item.data.copy() for item in (first, second)]
        state = optimizer.state_dict()

        reused_first = Parameter(snapshot[0].copy())
        reused_second = Parameter(snapshot[1].copy())
        resumed = build_optimizer([reused_first, reused_second], config)
        resumed.load_state_dict(state)
        reused_first.grad = np.array([[0.05, 0.06]], dtype=np.float32)
        reused_second.grad = np.array([[-0.01]], dtype=np.float32)
        resumed.step()

        expected_first = Parameter(snapshot[0].copy())
        expected_second = Parameter(snapshot[1].copy())
        reference = build_optimizer([expected_first, expected_second], config)
        reference.load_state_dict(state)
        expected_first.grad = reused_first.grad.copy()
        expected_second.grad = reused_second.grad.copy()
        reference.step()
        np.testing.assert_array_equal(reused_first.data, expected_first.data)
        np.testing.assert_array_equal(reused_second.data, expected_second.data)

    def test_state_rejects_incompatible_schema(self):
        parameter = Parameter(np.ones((2,), dtype=np.float32))
        optimizer = build_optimizer([parameter], OptimizerConfig(name="sgd"))
        state = optimizer.state_dict()
        state["version"] = 999
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(state)
        state["version"] = 1
        state["name"] = "adam"
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(state)


class GradientClippingTests(unittest.TestCase):
    def test_clip_grad_norm_scales_all_gradients(self):
        first = Parameter(np.zeros((2,), dtype=np.float32))
        second = Parameter(np.zeros((2,), dtype=np.float32))
        first.grad = np.array([3.0, 4.0], dtype=np.float32)
        second.grad = np.array([0.0, 0.0], dtype=np.float32)
        norm = clip_grad_norm([first, second], max_norm=2.5)
        self.assertAlmostEqual(norm, 5.0)
        np.testing.assert_allclose(first.grad, np.array([1.5, 2.0]), rtol=1e-6)

    def test_training_config_serialises_nested_optimiser(self):
        config = TrainingConfig(run_id="test", optimizer=OptimizerConfig(name="sgd", learning_rate=0.02))
        restored = TrainingConfig.from_dict(config.to_dict())
        self.assertEqual(restored.optimizer.name, "sgd")
        self.assertEqual(restored.optimizer.learning_rate, 0.02)

    def test_invalid_optimiser_config_rejected(self):
        with self.assertRaises(ValueError):
            OptimizerConfig(name="adam", learning_rate=0.0)
        with self.assertRaises(ValueError):
            OptimizerConfig(name="unknown")


if __name__ == "__main__":
    unittest.main()
