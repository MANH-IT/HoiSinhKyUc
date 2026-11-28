import numpy as np

from research.dip import _common
from research.dip.filters import blur_levels, gaussian_kernel


def estimate_noise_mad(image, *, sigma=1.0, radius=None, padding="reflect"):
    array = _common.validate(image, name="image")
    levels = _common.to_float_levels(array, name="image")
    kernel = gaussian_kernel(sigma=sigma, radius=radius)
    blurred = blur_levels(
        levels,
        sigma=sigma,
        radius=radius,
        padding=padding,
    )
    residual = levels - blurred
    centered = np.abs(residual - np.median(residual))
    mad = float(np.median(centered)) * 1.4826

    half = (kernel.shape[0] - 1) // 2
    center_weight = float(kernel[half, half])
    energy = float(np.sum(kernel ** 2))
    variance_factor = max(1.0 - 2.0 * center_weight + energy, 1e-12)
    estimate = mad / np.sqrt(variance_factor)

    return float(estimate if array.dtype == np.uint8 else estimate / 255.0)


def estimate_noise(image, *, sigma=1.0, radius=None, padding="reflect"):
    return estimate_noise_mad(
        image,
        sigma=sigma,
        radius=radius,
        padding=padding,
    )
