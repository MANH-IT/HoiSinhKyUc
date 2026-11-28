import numpy as np

from research.dip import _common


def bilateral_filter(
    image,
    *,
    radius=2,
    sigma_space=1.5,
    sigma_range=25.0,
    row_chunk=64,
):
    array = _common.validate(image, name="image")
    if array.ndim != 2:
        raise ValueError("bilateral_filter hien chi ho tro anh grayscale 2D")

    radius = _common.positive_int(radius, name="radius")
    sigma_space = _common.positive_float(sigma_space, name="sigma_space")
    sigma_range = _common.positive_float(sigma_range, name="sigma_range")
    row_chunk = _common.positive_int(row_chunk, name="row_chunk")

    levels = _common.to_float_levels(array, name="image")
    height, width = levels.shape
    padded = np.pad(levels, ((radius, radius), (radius, radius)), mode="reflect")

    result = np.zeros((height, width), dtype=np.float64)
    total_weight = np.zeros((height, width), dtype=np.float64)

    spatial_weights = np.empty((2 * radius + 1, 2 * radius + 1), dtype=np.float64)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance = dy * dy + dx * dx
            spatial_weights[dy + radius, dx + radius] = np.exp(
                -distance / (2.0 * sigma_space ** 2)
            )

    for start in range(0, height, row_chunk):
        end = min(start + row_chunk, height)
        block = padded[start : end + 2 * radius, :]
        windows = np.lib.stride_tricks.sliding_window_view(
            block,
            (2 * radius + 1, 2 * radius + 1),
        )
        center = windows[:, :, radius, radius]
        difference = windows - center[:, :, None, None]
        range_weights = np.exp(
            -(difference ** 2) / (2.0 * sigma_range ** 2)
        )

        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                local = range_weights[:, :, dy, dx]
                weight = spatial_weights[dy, dx] * local
                result[start:end] += weight * windows[:, :, dy, dx]
                total_weight[start:end] += weight

    return _common.from_levels(result / total_weight, array)
