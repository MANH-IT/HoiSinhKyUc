from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from research.dip import _common
from research.dip.filters import blur_levels
from research.dip.gamma import gamma_correct


def _uint8_image(image):
    levels = _common.to_float_levels(image)
    template = np.asarray(0, dtype=np.uint8)
    return _common.from_levels(levels, template)


def _restore_like(array, template):
    levels = _common.to_float_levels(array)
    return _common.from_levels(levels, template)


def _pil_mode(array):
    return "L" if array.ndim == 2 else "RGB"


def _resampling(name):
    names = {
        "NEAREST": Image.Resampling.NEAREST,
        "BILINEAR": Image.Resampling.BILINEAR,
        "BICUBIC": Image.Resampling.BICUBIC,
        "LANCZOS": Image.Resampling.LANCZOS,
    }
    key = str(name).upper()
    if key not in names:
        raise ValueError("resampling khong hop le")
    return names[key]


def add_gaussian_noise(image, *, sigma, seed):
    array = _common.validate(image, name="image")
    sigma = _common.nonnegative_float(sigma, name="sigma")
    levels = _common.to_float_levels(array, name="image")
    if sigma == 0.0:
        return array.copy()
    rng = np.random.default_rng(int(seed))
    noisy = levels + rng.normal(0.0, sigma, size=levels.shape)
    return _common.from_levels(noisy, array)


def gaussian_blur_degradation(image, *, sigma, radius=None):
    array = _common.validate(image, name="image")
    sigma = _common.positive_float(sigma, name="sigma")
    levels = _common.to_float_levels(array, name="image")
    blurred = blur_levels(levels, sigma=sigma, radius=radius)
    return _common.from_levels(blurred, array)


def add_scratches(
    image,
    *,
    count,
    width_range,
    length_range,
    intensity_range,
    seed,
):
    array = _common.validate(image, name="image")
    count = int(count)
    if count < 0:
        raise ValueError("count khong duoc am")
    if len(width_range) != 2 or len(length_range) != 2:
        raise ValueError("range cua scratch phai co 2 phan tu")
    if int(width_range[0]) < 1 or int(width_range[1]) < int(width_range[0]):
        raise ValueError("width_range khong hop le")
    if float(length_range[0]) <= 0.0 or float(length_range[1]) < float(length_range[0]):
        raise ValueError("length_range khong hop le")
    if float(intensity_range[0]) < 0.0 or float(intensity_range[1]) < float(intensity_range[0]):
        raise ValueError("intensity_range khong hop le")

    rng = np.random.default_rng(int(seed))
    height, width = array.shape[:2]
    bright = Image.new("L", (width, height), 0)
    dark = Image.new("L", (width, height), 0)
    bright_draw = ImageDraw.Draw(bright)
    dark_draw = ImageDraw.Draw(dark)
    details = []
    reference = float(min(height, width))

    for _ in range(count):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        length_px = max(1.0, float(rng.uniform(*length_range)) * reference)
        x1 = x0 + np.cos(angle) * length_px
        y1 = y0 + np.sin(angle) * length_px
        line_width = int(rng.integers(int(width_range[0]), int(width_range[1]) + 1))
        intensity = int(
            rng.integers(
                max(1, int(round(float(intensity_range[0])))),
                max(2, int(round(float(intensity_range[1]))) + 1),
            )
        )
        sign = 1 if rng.random() < 0.5 else -1
        target = bright_draw if sign > 0 else dark_draw
        target.line(
            (x0, y0, float(x1), float(y1)),
            fill=intensity,
            width=line_width,
        )
        details.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": round(float(x1), 3),
                "y1": round(float(y1), 3),
                "angle_deg": round(np.degrees(angle) % 360.0, 3),
                "length_px": round(length_px, 3),
                "width": line_width,
                "intensity": intensity,
                "sign": sign,
            }
        )

    bright_mask = np.asarray(bright, dtype=np.float64)
    dark_mask = np.asarray(dark, dtype=np.float64)
    mask = (np.maximum(bright_mask, dark_mask) > 0).astype(np.uint8) * 255
    levels = _common.to_float_levels(array, name="image")
    if levels.ndim == 3:
        bright_values = bright_mask[:, :, None]
        dark_values = dark_mask[:, :, None]
    else:
        bright_values = bright_mask
        dark_values = dark_mask
    damaged = np.clip(levels + bright_values - dark_values, 0.0, 255.0)
    return _common.from_levels(damaged, array), mask, details


def create_missing_mask(image, *, count, area_range, irregularity_range, seed):
    array = _common.validate(image, name="image")
    count = int(count)
    if count < 0:
        raise ValueError("count khong duoc am")
    if len(area_range) != 2 or len(irregularity_range) != 2:
        raise ValueError("range cua mask phai co 2 phan tu")
    if float(area_range[0]) <= 0.0 or float(area_range[1]) < float(area_range[0]):
        raise ValueError("area_range khong hop le")
    if not 0.0 <= float(irregularity_range[0]) <= float(irregularity_range[1]) < 1.0:
        raise ValueError("irregularity_range khong hop le")

    rng = np.random.default_rng(int(seed))
    height, width = array.shape[:2]
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    details = []

    for _ in range(count):
        fraction = float(rng.uniform(*area_range))
        radius = max(1.0, np.sqrt(fraction * height * width / np.pi))
        center_x = float(rng.uniform(0.0, width))
        center_y = float(rng.uniform(0.0, height))
        irregularity = float(rng.uniform(*irregularity_range))
        points_count = int(rng.integers(6, 13))
        angles = (
            np.linspace(0.0, 2.0 * np.pi, points_count, endpoint=False)
            + rng.uniform(0.0, 2.0 * np.pi / points_count)
        )
        radii = radius * rng.uniform(
            1.0 - irregularity,
            1.0 + irregularity,
            size=points_count,
        )
        points = [
            (
                center_x + np.cos(angle) * distance,
                center_y + np.sin(angle) * distance,
            )
            for angle, distance in zip(angles, radii)
        ]
        draw.polygon(points, fill=255)
        details.append(
            {
                "center_x": round(center_x, 3),
                "center_y": round(center_y, 3),
                "radius_px": round(float(radius), 3),
                "area_fraction": round(fraction, 6),
                "irregularity": round(irregularity, 6),
                "points": points_count,
            }
        )

    return np.asarray(canvas, dtype=np.uint8), details


def apply_missing_mask(image, mask, *, fill_level, noise_sigma=0.0, seed=0):
    array = _common.validate(image, name="image")
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2 or mask_array.shape != array.shape[:2]:
        raise ValueError("mask phai co cung kich thuoc khong gian")
    if mask_array.dtype == np.bool_:
        mask_values = mask_array.astype(np.float64) * 255.0
    elif np.issubdtype(mask_array.dtype, np.number):
        mask_values = mask_array.astype(np.float64)
    else:
        raise TypeError("mask phai la mang so")
    if mask_values.min() < 0.0 or mask_values.max() > 255.0:
        raise ValueError("mask phai nam trong [0, 255]")

    fill_level = float(fill_level)
    if not 0.0 <= fill_level <= 255.0:
        raise ValueError("fill_level phai nam trong [0, 255]")
    noise_sigma = _common.nonnegative_float(noise_sigma, name="noise_sigma")
    levels = _common.to_float_levels(array, name="image")
    alpha = mask_values / 255.0
    if levels.ndim == 3:
        alpha = alpha[:, :, None]
    rng = np.random.default_rng(int(seed))
    filler = np.full_like(levels, fill_level)
    if noise_sigma > 0.0:
        filler += rng.normal(0.0, noise_sigma, size=filler.shape)
    combined = levels * (1.0 - alpha) + filler * alpha
    return _common.from_levels(combined, array)


def apply_fading(image, *, brightness, contrast, gamma):
    array = _common.validate(image, name="image")
    brightness = _common.positive_float(brightness, name="brightness")
    contrast = _common.positive_float(contrast, name="contrast")
    gamma = _common.positive_float(gamma, name="gamma")
    levels = _common.to_float_levels(array, name="image")
    adjusted = (levels - 127.5) * contrast + 127.5
    adjusted *= brightness
    normalized = np.clip(adjusted / 255.0, 0.0, 1.0)
    corrected = gamma_correct(normalized, gamma=gamma)
    return _common.from_levels(_common.to_float_levels(corrected), array)


def jpeg_compression(image, *, quality, subsampling=2):
    array = _common.validate(image, name="image")
    quality = int(quality)
    if not 1 <= quality <= 100:
        raise ValueError("quality phai nam trong [1, 100]")
    if int(subsampling) not in (0, 1, 2):
        raise ValueError("subsampling phai la 0, 1 hoac 2")

    uint8 = _uint8_image(array)
    mode = _pil_mode(uint8)
    buffer = BytesIO()
    Image.fromarray(uint8, mode=mode).save(
        buffer,
        format="JPEG",
        quality=quality,
        subsampling=int(subsampling),
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        result = np.asarray(decoded.convert(mode))
    return _restore_like(result, array)


def resolution_degradation(image, *, scale, down_filter="BILINEAR", up_filter="BICUBIC"):
    array = _common.validate(image, name="image")
    scale = float(scale)
    if scale <= 0.0 or scale > 1.0:
        raise ValueError("scale phai nam trong (0, 1]")
    if scale == 1.0:
        return array.copy()

    uint8 = _uint8_image(array)
    mode = _pil_mode(uint8)
    height, width = uint8.shape[:2]
    small_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    source = Image.fromarray(uint8, mode=mode)
    downsampled = source.resize(small_size, resample=_resampling(down_filter))
    restored = downsampled.resize((width, height), resample=_resampling(up_filter))
    return _restore_like(np.asarray(restored), array)
