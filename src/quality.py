import cv2
import numpy as np

from src import dip


_LAPLACIAN = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


def _as_bgr_and_gray(image):
    image = np.asarray(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), image
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray


def colorfulness(image):
    bgr, _ = _as_bgr_and_gray(image)
    blue, green, red = cv2.split(bgr.astype(np.float32))
    red_green = red - green
    yellow_blue = 0.5 * (red + green) - blue
    std = np.sqrt(red_green.std() ** 2 + yellow_blue.std() ** 2)
    mean = np.sqrt(red_green.mean() ** 2 + yellow_blue.mean() ** 2)
    return float(std + 0.3 * mean)


def sharpness(image):
    _, gray = _as_bgr_and_gray(image)
    return float(dip.convolution(gray, _LAPLACIAN).var())


def brightness(image):
    _, gray = _as_bgr_and_gray(image)
    return float(gray.mean())


def contrast(image):
    _, gray = _as_bgr_and_gray(image)
    return float(gray.std())


def noise(image):
    _, gray = _as_bgr_and_gray(image)
    smoothed = dip.gaussian_blur_float(gray, size=7, sigma=1.0)
    if gray.dtype == np.uint8:
        smoothed = np.clip(np.rint(smoothed), 0, 255).astype(np.uint8)
    residual = gray.astype(np.float32) - smoothed.astype(np.float32)
    return float(np.median(np.abs(residual)) * 1.4826)


def clipping(image):
    _, gray = _as_bgr_and_gray(image)
    pixels = gray.astype(np.float32) / 255.0
    shadow = float(np.mean(pixels <= 0.004))
    highlight = float(np.mean(pixels >= 0.996))
    return {"shadow": shadow, "highlight": highlight}


def analyze(image):
    image = np.asarray(image)
    height, width = image.shape[:2]
    _, gray = _as_bgr_and_gray(image)
    return {
        "width": int(width),
        "height": int(height),
        "brightness": brightness(gray),
        "contrast": contrast(gray),
        "sharpness": sharpness(gray),
        "colorfulness": colorfulness(image),
        "noise": noise(gray),
        "clipping": clipping(gray),
    }


LABELS = {
    "width": "Width",
    "height": "Height",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "sharpness": "Laplacian sharpness",
    "colorfulness": "Colorfulness",
    "noise": "Noise (MAD)",
}


def format_report(before, after):
    lines = [
        f"{'Metric':<22}{'Before':>14}{'After':>14}",
        "-" * 50,
    ]
    for key, label in LABELS.items():
        lines.append(
            f"{label:<22}{before[key]:>14.2f}{after[key]:>14.2f}"
        )

    before_clip = before["clipping"]
    after_clip = after["clipping"]
    lines.append(
        "Clipping shadow  "
        f"{before_clip['shadow'] * 100:>12.2f}%"
        f"{after_clip['shadow'] * 100:>13.2f}%"
    )
    lines.append(
        "Clipping highlight"
        f"{before_clip['highlight'] * 100:>12.2f}%"
        f"{after_clip['highlight'] * 100:>13.2f}%"
    )
    return "\n".join(lines)
