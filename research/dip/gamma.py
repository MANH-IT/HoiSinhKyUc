import numpy as np

from research.dip import _common


def gamma_correct(image, gamma=1.0, *, output_dtype=None):
    array = _common.validate(image, name="image")
    gamma = _common.positive_float(gamma, name="gamma")
    normalized = _common.to_float_levels(array, name="image") / 255.0
    corrected = np.power(normalized, gamma) * 255.0
    return _common.from_levels(corrected, array, output_dtype=output_dtype)
