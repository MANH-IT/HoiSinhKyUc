import cv2
import numpy as np

from src.preprocessing import unsharp_mask


def _split_bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), True
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR), False
    return image, False


def _restore_depth(result_bgr, was_gray):
    if was_gray:
        return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2GRAY)
    return result_bgr


def smooth_chroma(image, strength=0.5, diameter=7):
    if strength <= 0:
        return image.copy()

    bgr, was_gray = _split_bgr(np.asarray(image))
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    strength = float(np.clip(strength, 0.0, 1.0))
    diameter = max(3, int(diameter) | 1)
    sigma = 15.0 + 60.0 * strength

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)

    a_smooth = cv2.bilateralFilter(a_channel, diameter, sigma, sigma)
    b_smooth = cv2.bilateralFilter(b_channel, diameter, sigma, sigma)

    a_channel = cv2.addWeighted(
        a_channel, 1.0 - strength, a_smooth, strength, 0
    )
    b_channel = cv2.addWeighted(
        b_channel, 1.0 - strength, b_smooth, strength, 0
    )

    merged = cv2.merge((lightness, a_channel, b_channel))
    result = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return _restore_depth(result, was_gray)


def auto_white_balance(image, strength=0.3, low=0.5, high=99.5):
    if strength <= 0:
        return image.copy()

    bgr, was_gray = _split_bgr(np.asarray(image))
    if was_gray:
        return image.copy()

    strength = float(np.clip(strength, 0.0, 1.0))
    source = bgr.astype(np.float32)
    balanced = source.copy()

    for channel in range(3):
        values = source[:, :, channel]
        low_value = float(np.percentile(values, low))
        high_value = float(np.percentile(values, high))
        span = high_value - low_value
        if span < 1e-3:
            continue
        stretched = np.clip(
            (values - low_value) * (255.0 / span),
            0.0,
            255.0,
        )
        balanced[:, :, channel] = (
            values * (1.0 - strength) + stretched * strength
        )

    result = np.clip(balanced, 0, 255).astype(np.uint8)
    return _restore_depth(result, was_gray)


def finish(
    image,
    sharpen=0.2,
    sharpen_radius=1.5,
    sharpen_threshold=4.0,
    chroma_smooth=0.0,
    white_balance=0.0,
):
    result = np.asarray(image)
    if white_balance > 0:
        result = auto_white_balance(result, strength=white_balance)
    if chroma_smooth > 0:
        result = smooth_chroma(result, strength=chroma_smooth)
    return unsharp_mask(
        result,
        amount=sharpen,
        radius=sharpen_radius,
        threshold=sharpen_threshold,
    )
