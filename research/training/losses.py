"""Reconstruction losses built on the existing Phase 3 autograd Tensor."""

from typing import Any, Tuple

import numpy as np

from research.models.hkr_net.core import Tensor


def normalize_mask(mask: Any, expected_shape: Tuple[int, ...]) -> np.ndarray:
    """Return a float32 [0, 1] mask shaped (B, 1, H, W).

    Phase 2 stores damage masks as uint8 0/255, where 255 means damaged.
    Integer masks are divided by 255; floating masks already in [0, 1] are
    kept as-is. Missing masks are handled by the data loader, not here.
    """

    data = mask.data if isinstance(mask, Tensor) else np.asarray(mask)
    if not np.issubdtype(data.dtype, np.number) and data.dtype != np.bool_:
        raise TypeError("mask phai la mang so")
    if data.ndim == 2:
        data = data[None, None, :, :]
    elif data.ndim == 3:
        data = data[:, None, :, :] if data.shape[0] == expected_shape[0] else data[None, :, :, :]
    elif data.ndim != 4:
        raise ValueError("mask phai co dang HW, BHW, B1HW hoac BCHW")
    if data.shape[0] != expected_shape[0] or data.shape[2:] != tuple(expected_shape[2:]):
        raise ValueError("mask khong khop shape cua prediction")
    if data.shape[1] != 1:
        raise ValueError("mask phai co dung 1 kenh")
    if data.dtype == np.bool_:
        result = data.astype(np.float32)
    elif np.issubdtype(data.dtype, np.integer):
        if data.min() < 0 or data.max() > 255:
            raise ValueError("mask nguyen phai nam trong [0, 255]")
        result = data.astype(np.float32) / 255.0
    else:
        values = data.astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("mask chua NaN hoac Inf")
        result = values / 255.0 if values.max() > 1.0 else values
        if result.min() < 0.0 or result.max() > 1.0:
            raise ValueError("mask phai nam trong [0, 1] sau chuan hoa")
    return np.ascontiguousarray(result, dtype=np.float32)


def _prediction_and_target(prediction: Any, target: Any):
    if not isinstance(prediction, Tensor):
        raise TypeError("prediction phai la Tensor")
    values = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=np.float32)
    if prediction.data.ndim != 4:
        raise ValueError("prediction phai co dang NCHW")
    if values.shape != prediction.shape:
        raise ValueError("target khong khop shape cua prediction")
    if not np.isfinite(prediction.data).all() or not np.isfinite(values).all():
        raise ValueError("prediction hoac target chua NaN/Inf")
    return prediction, np.asarray(values, dtype=np.float32)


def _scalar_node(prediction: Tensor, value: float, gradient: np.ndarray) -> Tensor:
    result = Tensor(
        np.array(float(value), dtype=np.float32),
        requires_grad=prediction.requires_grad,
        parents=(prediction,),
        backward_fn=lambda grad: (
            np.asarray(gradient, dtype=np.float32) * float(np.asarray(grad).reshape(-1)[0]),
        ),
    )
    return result


def _base_difference(prediction: Tensor, target: np.ndarray, l1_weight: float, mse_weight: float):
    difference = prediction.data - target
    value = l1_weight * np.abs(difference) + mse_weight * difference * difference
    derivative = l1_weight * np.sign(difference) + 2.0 * mse_weight * difference
    return difference, value, derivative


def l1_loss(prediction: Any, target: Any) -> Tensor:
    """Mean absolute error between prediction and target."""

    prediction, target = _prediction_and_target(prediction, target)
    difference = prediction.data - target
    count = int(difference.size)
    gradient = np.sign(difference) / count
    return _scalar_node(prediction, float(np.mean(np.abs(difference))), gradient)


def mse_loss(prediction: Any, target: Any) -> Tensor:
    """Mean squared error between prediction and target."""

    prediction, target = _prediction_and_target(prediction, target)
    difference = prediction.data - target
    count = int(difference.size)
    gradient = 2.0 * difference / count
    return _scalar_node(prediction, float(np.mean(difference * difference)), gradient)


def reconstruction_loss(
    prediction: Any,
    target: Any,
    *,
    l1_weight: float = 1.0,
    mse_weight: float = 0.0,
) -> Tensor:
    """Weighted combination ``lambda1 * L1 + lambda2 * MSE``."""

    prediction, target = _prediction_and_target(prediction, target)
    l1 = float(l1_weight)
    mse = float(mse_weight)
    if l1 < 0.0 or mse < 0.0 or l1 + mse <= 0.0:
        raise ValueError("tổng l1_weight va mse_weight phai lon hon 0")
    _, value, derivative = _base_difference(prediction, target, l1, mse)
    count = int(value.size)
    return _scalar_node(prediction, float(np.mean(value)), derivative / count)


def mask_aware_reconstruction_loss(
    prediction: Any,
    target: Any,
    mask: Any,
    *,
    l1_weight: float = 1.0,
    mse_weight: float = 0.0,
    masked_weight: float = 1.0,
    unmasked_weight: float = 0.0,
    damage_threshold: float = 0.5,
) -> Tensor:
    """Mask-aware loss ``alpha * L_masked + beta * L_unmasked``.

    Damaged pixels are those with normalised mask >= damage_threshold. If a
    region is empty (mask all 0 or all 1), that term falls back to the full
    image mean so training never degenerates to a constant zero loss.
    """

    prediction, target = _prediction_and_target(prediction, target)
    l1 = float(l1_weight)
    mse = float(mse_weight)
    alpha = float(masked_weight)
    beta = float(unmasked_weight)
    threshold = float(damage_threshold)
    if l1 < 0.0 or mse < 0.0 or l1 + mse <= 0.0:
        raise ValueError("tổng l1_weight va mse_weight phai lon hon 0")
    if alpha < 0.0 or beta < 0.0 or alpha + beta <= 0.0:
        raise ValueError("tổng masked_weight va unmasked_weight phai lon hon 0")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("damage_threshold phai nam trong (0, 1]")
    mask_values = np.broadcast_to(normalize_mask(mask, prediction.shape), prediction.shape)
    _, value, derivative = _base_difference(prediction, target, l1, mse)

    damaged = mask_values >= threshold
    selections = (damaged, ~damaged)
    weights = (alpha, beta)
    total = 0.0
    gradient = np.zeros_like(value, dtype=np.float32)
    counts = []
    for selector, weight in zip(selections, weights):
        count = int(np.count_nonzero(selector))
        counts.append(count)
        if weight == 0.0:
            continue
        if count == 0:
            chosen = np.ones_like(value, dtype=bool)
            count = int(value.size)
        else:
            chosen = selector
        selected_value = float(np.mean(value[chosen]))
        total += weight * selected_value
        gradient[chosen] += (weight / count) * derivative[chosen]

    result = _scalar_node(prediction, total, gradient)
    result.mask_fallback = {
        "masked_empty": counts[0] == 0 and alpha > 0.0,
        "unmasked_empty": counts[1] == 0 and beta > 0.0,
    }
    result.masked_count = counts[0]
    result.unmasked_count = counts[1]
    return result
