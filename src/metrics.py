"""Chi so danh gia chat luong anh tu cai dat.

PSNR, SSIM (Wang et al., 2004), MSE/MAE va entropy Shannon duoc tinh bang
NumPy, khong phu thuoc scikit-image. Cac chi so khong can tham chieu
(BRISQUE/NIQE) chi kha dung khi moi truong co OpenCV contrib; neu thieu,
ham tra ve None thay vi loi.
"""

import cv2
import numpy as np

from src.dip import gaussian_blur_float


def _as_gray(image):
    array = np.asarray(image)
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[2] == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)


def _as_gray_float(image):
    return _as_gray(image).astype(np.float64)


def _as_gray_uint8(image):
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    return _as_gray(array)


def _validate_pair(reference, image):
    reference = np.asarray(reference)
    image = np.asarray(image)
    if reference.shape != image.shape:
        raise ValueError(
            "Anh tham chieu va anh can danh gia phai cung kich thuoc"
        )
    return reference, image


def mse(reference, image):
    reference, image = _validate_pair(reference, image)
    diff = reference.astype(np.float64) - image.astype(np.float64)
    return float(np.mean(diff ** 2))


def mae(reference, image):
    reference, image = _validate_pair(reference, image)
    diff = reference.astype(np.float64) - image.astype(np.float64)
    return float(np.mean(np.abs(diff)))


def psnr(reference, image, data_range=255.0):
    error = mse(reference, image)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / error))


def ssim(
    reference,
    image,
    data_range=255.0,
    window_size=11,
    sigma=1.5,
    full=False,
):
    reference, image = _validate_pair(reference, image)
    x = _as_gray_float(reference)
    y = _as_gray_float(image)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = gaussian_blur_float(x, window_size, sigma)
    mu_y = gaussian_blur_float(y, window_size, sigma)
    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x_sq = gaussian_blur_float(x * x, window_size, sigma) - mu_x_sq
    sigma_y_sq = gaussian_blur_float(y * y, window_size, sigma) - mu_y_sq
    sigma_xy = gaussian_blur_float(x * y, window_size, sigma) - mu_xy

    sigma_x_sq = np.maximum(sigma_x_sq, 0.0)
    sigma_y_sq = np.maximum(sigma_y_sq, 0.0)

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator
    score = float(np.mean(ssim_map))
    if full:
        return score, ssim_map
    return score


def entropy(image, normalized=False):
    gray = _as_gray_uint8(image)
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    value = float(-np.sum(probabilities * np.log2(probabilities)))
    if normalized:
        return value / 8.0
    return value


def evaluate(reference, image, data_range=255.0):
    return {
        "psnr": psnr(reference, image, data_range=data_range),
        "ssim": ssim(reference, image, data_range=data_range),
        "mse": mse(reference, image),
        "mae": mae(reference, image),
        "entropy": entropy(image),
    }


def _quality_factory(name):
    quality = getattr(cv2, "quality", None)
    if quality is None:
        return None
    factory = getattr(quality, name, None)
    return factory if factory is not None else None


def brisque(image):
    factory = _quality_factory("QualityBRISQUE_create")
    if factory is None:
        return None
    try:
        scorer = factory()
        score = scorer.compute(cv2.cvtColor(_as_gray_uint8(image), cv2.COLOR_GRAY2BGR))
        return float(score[0])
    except Exception:
        return None


def niqe(image):
    factory = _quality_factory("QualityNIQE_create")
    if factory is None:
        return None
    try:
        scorer = factory()
        score = scorer.compute(cv2.cvtColor(_as_gray_uint8(image), cv2.COLOR_GRAY2BGR))
        return float(score[0])
    except Exception:
        return None


def no_reference_metrics(image):
    return {
        "brisque": brisque(image),
        "niqe": niqe(image),
    }
