import cv2
import numpy as np

from src import dip


def _odd(value):
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def denoise(image, method="median", strength=3, implementation="opencv"):
    if method == "none":
        return image.copy()

    if method == "median":
        if implementation == "manual":
            return dip.median_filter(image, _odd(strength))
        return cv2.medianBlur(image, _odd(strength))

    if method == "nlm":
        h = float(max(1, strength))
        if image.ndim == 2:
            return cv2.fastNlMeansDenoising(image, None, h, 7, 21)
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)

    if method == "bilateral":
        diameter = max(3, _odd(int(strength) * 2 + 1))
        sigma = float(max(5, int(strength) * 12))
        return cv2.bilateralFilter(
            image,
            diameter,
            sigma,
            sigma,
        )

    raise ValueError(f"Bo loc khong ho tro: {method}")


def enhance_contrast(
    image,
    clip_limit=2.0,
    tile_grid_size=(8, 8),
    implementation="opencv",
):
    if clip_limit <= 0:
        return image.copy()

    if implementation == "manual":
        return dip.clahe(image, clip_limit=clip_limit, tile_grid=tile_grid_size)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tuple(tile_grid_size),
    )

    if image.ndim == 2:
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    lightness = clahe.apply(lightness)
    merged = cv2.merge((lightness, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def adjust_gamma(image, gamma=1.0):
    if gamma <= 0:
        raise ValueError("Gamma phai lon hon 0")
    if abs(gamma - 1.0) < 1e-9:
        return image.copy()

    inverse = 1.0 / float(gamma)
    table = np.array(
        [((index / 255.0) ** inverse) * 255 for index in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, table)


def unsharp_mask(image, amount=0.0, radius=3.0, threshold=0.0):
    if amount <= 0:
        return image.copy()

    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=float(radius))
    sharpened = cv2.addWeighted(
        image,
        1.0 + amount,
        blurred,
        -amount,
        0,
    )

    if threshold <= 0:
        return sharpened

    difference = cv2.absdiff(image, blurred)
    if difference.ndim == 3:
        difference = difference.max(axis=2)

    mask = (difference > float(threshold)).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.0)
    if image.ndim == 3:
        mask = mask[:, :, None]

    blended = (
        sharpened.astype(np.float32) * mask
        + image.astype(np.float32) * (1.0 - mask)
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def upscale_lanczos(image, scale=2):
    scale = int(scale)
    if scale < 1:
        raise ValueError("He so phong to phai >= 1")
    if scale == 1:
        return image.copy()

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_LANCZOS4,
    )


def preprocess(
    image,
    denoise_method="median",
    denoise_strength=3,
    clahe_clip=2.0,
    gamma=1.0,
    implementation="opencv",
):
    result = denoise(
        image,
        method=denoise_method,
        strength=denoise_strength,
        implementation=implementation,
    )
    result = enhance_contrast(
        result,
        clip_limit=clahe_clip,
        implementation=implementation,
    )
    result = adjust_gamma(result, gamma=gamma)
    return result
