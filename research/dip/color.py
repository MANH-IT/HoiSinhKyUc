import numpy as np

from research.dip import _common


def rgb_to_gray(image, *, channel_order="rgb", output_dtype=None):
    array = _common.validate(image, name="image", channels=3)
    order = _common.channel_order(channel_order)
    levels = _common.to_float_levels(array, name="image")
    if order == "bgr":
        levels = levels[:, :, ::-1]
    red = levels[:, :, 0]
    green = levels[:, :, 1]
    blue = levels[:, :, 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    return _common.from_levels(gray, array, output_dtype=output_dtype)


def bgr_to_gray(image, *, output_dtype=None):
    return rgb_to_gray(
        image,
        channel_order="bgr",
        output_dtype=output_dtype,
    )


def gray_to_rgb(image, *, output_dtype=None):
    array = _common.validate(image, name="image")
    if array.ndim != 2:
        raise ValueError("gray_to_rgb chi nhan anh grayscale 2D")
    gray = _common.to_float_levels(array, name="image")
    rgb = np.stack((gray, gray, gray), axis=2)
    return _common.from_levels(rgb, array, output_dtype=output_dtype)


def rgb_to_hsv(image, *, channel_order="rgb"):
    array = _common.validate(image, name="image", channels=3)
    order = _common.channel_order(channel_order)
    levels = _common.to_float_levels(array, name="image") / 255.0
    if order == "bgr":
        levels = levels[:, :, ::-1]
    red = levels[:, :, 0]
    green = levels[:, :, 1]
    blue = levels[:, :, 2]

    maximum = np.max(levels, axis=2)
    minimum = np.min(levels, axis=2)
    delta = maximum - minimum
    value = maximum

    saturation = np.zeros_like(maximum)
    nonzero = maximum > 0.0
    saturation[nonzero] = delta[nonzero] / maximum[nonzero]

    hue = np.zeros_like(maximum)
    active = delta > 0.0
    safe_delta = np.where(active, delta, 1.0)
    red_mask = active & (maximum == red)
    green_mask = active & ~red_mask & (maximum == green)
    blue_mask = active & ~red_mask & ~green_mask

    hue[red_mask] = (60.0 * ((green - blue) / safe_delta)[red_mask]) % 360.0
    hue[green_mask] = 60.0 * (((blue - red) / safe_delta)[green_mask] + 2.0)
    hue[blue_mask] = 60.0 * (((red - green) / safe_delta)[blue_mask] + 4.0)
    hue %= 360.0

    return np.stack((hue, saturation, value), axis=2)
