"""Bo loc tu cai dat bang NumPy: chuyen xam, loc song phuong (bilateral),
lam net unsharp mask.

Khong goi ham xu ly anh cua OpenCV. Quy uoc anh mau theo thu tu BGR
(giong OpenCV) de dung chung voi cac module khac trong du an.
"""

import numpy as np

from src import dip

# He so ITU-R BT.601: Y = 0.299 R + 0.587 G + 0.114 B
_BT601 = np.array([0.114, 0.587, 0.299], dtype=np.float64)  # thu tu B, G, R


def _clip_uint8(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def to_gray(image):
    """Chuyen anh BGR sang anh xam theo BT.601. Anh xam tra ve nguyen ban."""
    array = np.asarray(image)
    if array.ndim == 2:
        return array.copy()
    values = array[:, :, :3].astype(np.float64) @ _BT601
    if array.dtype == np.uint8:
        return _clip_uint8(values)
    return values.astype(array.dtype)


def bilateral_filter(image, diameter=7, sigma_space=3.0, sigma_color=25.0):
    """Loc song phuong (Tomasi & Manduchi, 1998).

    I'(p) = (1/W_p) * sum_q G_s(||p-q||) * G_r(|I(p)-I(q)|) * I(q)
    G_s(d) = exp(-d^2 / (2 sigma_s^2)), G_r(d) = exp(-d^2 / (2 sigma_r^2)).

    Cai dat vector hoa: duyet tung do lech (dy, dx) trong cua so, cong don
    tu so va mau so tren toan anh, nen chi phi O(d^2 * N) phep toan mang.
    Voi anh mau, khoang cach cuong do lay theo chuan Euclid tren 3 kenh.
    """
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError("Anh phai la 2D hoac 3D")
    radius = max(1, int(diameter) // 2)
    src = array.astype(np.float64)
    single = src.ndim == 2
    if single:
        src = src[:, :, None]

    height, width = src.shape[:2]
    padded = np.pad(src, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    numerator = np.zeros_like(src)
    denominator = np.zeros((height, width, 1), dtype=np.float64)
    inv_space = 1.0 / (2.0 * float(sigma_space) ** 2)
    inv_color = 1.0 / (2.0 * float(sigma_color) ** 2)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            dist2 = dy * dy + dx * dx
            if dist2 > radius * radius:
                continue  # cua so tron giong OpenCV
            shifted = padded[radius + dy:radius + dy + height, radius + dx:radius + dx + width, :]
            diff2 = np.sum((shifted - src) ** 2, axis=2, keepdims=True)
            weight = np.exp(-dist2 * inv_space - diff2 * inv_color)
            numerator += weight * shifted
            denominator += weight

    out = numerator / denominator
    if single:
        out = out[:, :, 0]
    return _clip_uint8(out) if array.dtype == np.uint8 else out.astype(array.dtype)


def unsharp_mask(image, amount=0.5, sigma=1.5, threshold=0.0):
    """Lam net: I_s = I + amount * (I - G_sigma * I), chi ap dung o pixel
    co |I - G*I| > threshold (tranh khuech dai nhieu o vung phang)."""
    array = np.asarray(image)
    size = int(2 * round(3 * float(sigma)) + 1)
    blurred = dip.gaussian_blur_float(array.astype(np.float64), size=size, sigma=float(sigma))
    detail = array.astype(np.float64) - blurred
    sharpened = array.astype(np.float64) + float(amount) * detail
    if threshold > 0:
        magnitude = np.abs(detail)
        if magnitude.ndim == 3:
            magnitude = magnitude.max(axis=2, keepdims=True)
        sharpened = np.where(magnitude > float(threshold), sharpened, array.astype(np.float64))
    return _clip_uint8(sharpened) if array.dtype == np.uint8 else sharpened


def gamma_correction(image, gamma=1.0):
    """Hieu chinh gamma bang bang tra (LUT) tu tao: O = 255 * (I/255)^(1/gamma)."""
    if gamma <= 0:
        raise ValueError("Gamma phai > 0")
    table = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** (1.0 / gamma)), 0, 255).astype(np.uint8)
    return table[np.asarray(image, dtype=np.uint8)]
