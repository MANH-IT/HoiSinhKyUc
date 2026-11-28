"""Minimal SGD and Adam optimisers for the NumPy autograd Tensor."""

from typing import Any, Dict, List, Sequence

import numpy as np

from research.models.hkr_net.core import Parameter
from research.training.config import OptimizerConfig

STATE_VERSION = 1


class OptimizerError(ValueError):
    """Raised for invalid gradients or incompatible optimiser state."""


class Optimizer:
    """Base class that updates every trainable parameter in order."""

    name = "base"

    def __init__(self, parameters: Sequence[Parameter], config: OptimizerConfig) -> None:
        if config.normalized_name != self.name:
            raise OptimizerError(f"config optimizer khong khop: {config.name}")
        self.parameters = list(parameters)
        if not self.parameters:
            raise OptimizerError("danh sach parameter rong")
        for parameter in self.parameters:
            if not isinstance(parameter, Parameter):
                raise TypeError("optimizer chi nhan Parameter")
            if not parameter.requires_grad:
                raise OptimizerError("parameter khong yeu cau gradient")
        self.config = config
        self.state: List[Dict[str, Any]] = self._initial_state()

    def _initial_state(self) -> List[Dict[str, Any]]:
        return [{} for _ in self.parameters]

    def _validate_gradient(self, parameter: Parameter, gradient: np.ndarray) -> np.ndarray:
        values = np.asarray(gradient, dtype=np.float64)
        if values.shape != parameter.shape:
            raise OptimizerError("gradient khong khop shape cua parameter")
        if not np.isfinite(values).all():
            raise OptimizerError("gradient chua NaN hoac Inf")
        return values

    def step(self) -> int:
        """Apply one update to all parameters and return the update count."""

        raise NotImplementedError

    def state_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable snapshot of all optimiser state."""

        serialised = []
        for item in self.state:
            serialised.append(
                {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in item.items()}
            )
        return {
            "version": STATE_VERSION,
            "name": self.name,
            "config": self.config.to_dict(),
            "state": serialised,
        }

    def load_state_dict(self, payload: Dict[str, Any]) -> None:
        """Restore optimiser state after schema and shape validation."""

        if not isinstance(payload, dict):
            raise OptimizerError("optimizer state phai la dict")
        if payload.get("version") != STATE_VERSION:
            raise OptimizerError("phien ban optimizer state khong tuong thich")
        if payload.get("name") != self.name:
            raise OptimizerError("ten optimizer trong state khong khop")
        if OptimizerConfig.from_dict(payload.get("config", {})) != self.config:
            raise OptimizerError("config optimizer trong state khong khop")
        entries = payload.get("state")
        if not isinstance(entries, list) or len(entries) != len(self.parameters):
            raise OptimizerError("so luong state khong khop so luong parameter")
        restored = []
        for parameter, entry in zip(self.parameters, entries):
            if not isinstance(entry, dict):
                raise OptimizerError("state cua parameter phai la dict")
            restored.append(
                {
                    key: np.asarray(value, dtype=np.float64).reshape(parameter.shape)
                    if isinstance(value, list)
                    else int(value)
                    for key, value in entry.items()
                }
            )
        self.state = restored


class SGD(Optimizer):
    """Plain SGD with optional classical momentum."""

    name = "sgd"

    def step(self) -> int:
        learning_rate = self.config.learning_rate
        momentum = self.config.momentum
        decay = self.config.weight_decay
        for index, parameter in enumerate(self.parameters):
            gradient = self._validate_gradient(parameter, parameter.grad)
            values = parameter.data.astype(np.float64, copy=True)
            if decay > 0.0:
                values -= learning_rate * decay * values
            if momentum > 0.0:
                velocity = self.state[index].setdefault(
                    "velocity", np.zeros(parameter.shape, dtype=np.float64)
                )
                velocity = np.asarray(velocity, dtype=np.float64)
                velocity *= momentum
                velocity += gradient
                self.state[index]["velocity"] = velocity
                values -= learning_rate * velocity
            else:
                values -= learning_rate * gradient
            parameter.data[...] = values.astype(np.float32)
        return len(self.parameters)


class Adam(Optimizer):
    """Adam with bias correction and decoupled weight decay."""

    name = "adam"

    def step(self) -> int:
        learning_rate = self.config.learning_rate
        beta1 = self.config.beta1
        beta2 = self.config.beta2
        epsilon = self.config.epsilon
        decay = self.config.weight_decay
        for index, parameter in enumerate(self.parameters):
            gradient = self._validate_gradient(parameter, parameter.grad)
            entry = self.state[index]
            first = np.asarray(entry.setdefault("m", np.zeros(parameter.shape, dtype=np.float64)), dtype=np.float64)
            second = np.asarray(entry.setdefault("v", np.zeros(parameter.shape, dtype=np.float64)), dtype=np.float64)
            step_index = int(entry.get("step", 0)) + 1
            first *= beta1
            first += (1.0 - beta1) * gradient
            second *= beta2
            second += (1.0 - beta2) * gradient * gradient
            corrected_first = first / (1.0 - beta1 ** step_index)
            corrected_second = second / (1.0 - beta2 ** step_index)
            values = parameter.data.astype(np.float64, copy=True)
            if decay > 0.0:
                values -= learning_rate * decay * values
            values -= learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
            entry["m"] = first
            entry["v"] = second
            entry["step"] = step_index
            parameter.data[...] = values.astype(np.float32)
        return len(self.parameters)


def build_optimizer(parameters: Sequence[Parameter], config: OptimizerConfig) -> Optimizer:
    """Create the optimiser selected by ``config``."""

    if config.normalized_name == "sgd":
        return SGD(parameters, config)
    if config.normalized_name == "adam":
        return Adam(parameters, config)
    raise OptimizerError(f"optimizer khong duoc ho tro: {config.name}")


def _valid_gradients(parameters: Sequence[Parameter]) -> List[np.ndarray]:
    gradients = []
    for parameter in parameters:
        gradient = np.asarray(parameter.grad, dtype=np.float64)
        if gradient.shape != parameter.shape or not np.isfinite(gradient).all():
            raise OptimizerError("gradient khong hop le")
        gradients.append(gradient)
    return gradients


def global_grad_norm(parameters: Sequence[Parameter]) -> float:
    """Return the global L2 norm of all current gradients."""

    gradients = _valid_gradients(parameters)
    return float(np.sqrt(sum(float(np.sum(value * value)) for value in gradients)))


def clip_grad_norm(parameters: Sequence[Parameter], max_norm: float) -> float:
    """Clip gradients by global L2 norm and return the pre-clip norm."""

    max_value = float(max_norm)
    if max_value <= 0.0:
        raise OptimizerError("max_norm phai lon hon 0")
    gradients = _valid_gradients(parameters)
    norm = float(np.sqrt(sum(float(np.sum(value * value)) for value in gradients)))
    if norm > max_value:
        scale = max_value / norm
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad[...] = (gradient * scale).astype(np.float32)
    return norm
