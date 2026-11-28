import numpy as np

from research.dip import _common


def gaussian_kernel(sigma=1.0, radius=None):
    sigma = _common.positive_float(sigma, name="sigma")
    if radius is None:
        computed = max(1, int(np.ceil(3.0 * sigma)))
    else:
        computed = _common.positive_int(radius, name="radius")
    offsets = np.arange(-computed, computed + 1, dtype=np.float64)
    line = np.exp(-(offsets ** 2) / (2.0 * sigma ** 2))
    line /= line.sum()
    return np.outer(line, line)


def _pad(levels, radius, padding):
    mode = {
        "reflect": "reflect",
        "edge": "edge",
        "constant": "constant",
    }[padding]
    widths = ((radius, radius), (radius, radius)) + ((0, 0),) * (levels.ndim - 2)
    return np.pad(levels, widths, mode=mode)


def blur_levels(levels, sigma=1.0, radius=None, padding="reflect"):
    levels = np.asarray(levels, dtype=np.float64)
    if levels.ndim not in (2, 3):
        raise ValueError("levels phai la mang 2D hoac 3D")
    mode = _common.padding_mode(padding)
    kernel = gaussian_kernel(sigma=sigma, radius=radius)
    half = (kernel.shape[0] - 1) // 2
    height, width = levels.shape[:2]
    padded = _pad(levels, half, mode)
    result = np.zeros_like(levels, dtype=np.float64)

    for dy in range(kernel.shape[0]):
        y_start = dy
        y_end = y_start + height
        for dx in range(kernel.shape[1]):
            x_start = dx
            x_end = x_start + width
            weight = kernel[dy, dx]
            result += weight * padded[y_start:y_end, x_start:x_end]

    return result


def gaussian_filter(image, sigma=1.0, radius=None, padding="reflect"):
    array = _common.validate(image, name="image")
    levels = _common.to_float_levels(array, name="image")
    blurred = blur_levels(levels, sigma=sigma, radius=radius, padding=padding)
    return _common.from_levels(blurred, array)
