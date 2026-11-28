import numpy as np

from research.dip import _common
from research.dip.filters import blur_levels


def unsharp_mask(
    image,
    *,
    strength=1.0,
    sigma=1.0,
    threshold=0.0,
    padding="reflect",
):
    array = _common.validate(image, name="image")
    strength = _common.nonnegative_float(strength, name="strength")
    sigma = _common.positive_float(sigma, name="sigma")
    threshold = _common.nonnegative_float(threshold, name="threshold")
    _common.padding_mode(padding)

    levels = _common.to_float_levels(array, name="image")
    blurred = blur_levels(levels, sigma=sigma, padding=padding)
    detail = levels - blurred

    if threshold > 0.0:
        magnitude = (
            np.max(np.abs(detail), axis=2)
            if detail.ndim == 3
            else np.abs(detail)
        )
        soft_mask = blur_levels(magnitude, sigma=1.0, padding=padding)
        mask = soft_mask > threshold
        if detail.ndim == 3:
            mask = mask[:, :, None]
        detail = detail * mask

    sharpened = levels + strength * detail
    return _common.from_levels(sharpened, array)
