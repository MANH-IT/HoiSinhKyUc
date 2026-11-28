"""Xu ly trong mien tan so: khu nhieu tuan hoan / luoi in bao (halftone)
bang bo loc chan dai (notch) tu dong phat hien dinh pho.

Anh chan dung liet si thuong duoc chup lai tu bao in, tren anh co luoi
diem in tuan hoan. Trong pho Fourier, luoi nay tao thanh cac dinh nhon
doi xung qua tam; triet tieu cac dinh do se xoa luoi ma giu chi tiet.
"""

import numpy as np

from src import dip
from src.filters_manual import to_gray


def log_spectrum(gray):
    """Pho bien do log(1 + |F(u,v)|) da dich tam (de hien thi)."""
    spectrum = np.fft.fftshift(np.fft.fft2(np.asarray(gray, dtype=np.float64)))
    return np.log1p(np.abs(spectrum))


def detect_periodic_peaks(gray, min_radius_ratio=0.06, k_sigma=5.0, max_peaks=40):
    """Tim cac dinh pho do nhieu tuan hoan.

    Dinh = diem ma log-pho vuot nen cuc bo (lam tron Gauss) hon k*sigma,
    nam ngoai hinh tron tan so thap ban kinh min_radius_ratio * min(H, W)
    (de khong xoa thanh phan cau truc chinh cua anh).
    Tra ve danh sach toa do (v, u) trong pho da dich tam.
    """
    logmag = log_spectrum(gray)
    h, w = logmag.shape
    background = dip.gaussian_blur_float(logmag, size=15, sigma=4.0)
    residual = logmag - background
    yy, xx = np.mgrid[0:h, 0:w]
    radius = np.hypot(yy - h // 2, xx - w // 2)
    valid = radius > float(min_radius_ratio) * min(h, w)
    values = residual[valid]
    median = np.median(values)
    mad = np.median(np.abs(values - median)) * 1.4826 + 1e-9
    candidates = valid & (residual > median + float(k_sigma) * mad)
    # Chi giu cuc dai dia phuong (3x3) de moi dinh chi lay mot diem.
    local_max = dip.dilation(residual, kernel_size=3)
    candidates &= residual >= local_max
    ys, xs = np.nonzero(candidates)
    order = np.argsort(-residual[ys, xs])[:max_peaks]
    return [(int(ys[i]), int(xs[i])) for i in order]


def notch_filter(gray, peaks, sigma=3.0):
    """Bo loc chan dai Gauss: H(u,v) = prod_k [1 - exp(-D_k^2 / (2 sigma^2))]
    voi D_k la khoang cach toi dinh thu k va dinh doi xung cua no."""
    h, w = np.asarray(gray).shape
    yy, xx = np.mgrid[0:h, 0:w]
    H = np.ones((h, w), dtype=np.float64)
    cy, cx = h // 2, w // 2
    for v, u in peaks:
        for py, px in ((v, u), (2 * cy - v, 2 * cx - u)):
            d2 = (yy - py) ** 2 + (xx - px) ** 2
            H *= 1.0 - np.exp(-d2 / (2.0 * sigma ** 2))
    return H


def remove_periodic_noise(image, min_radius_ratio=0.06, k_sigma=5.0, sigma=3.0, max_peaks=40):
    """G = F^{-1}{ H . F{I} }. Tra ve (anh_da_loc, H, danh_sach_dinh)."""
    gray = to_gray(image).astype(np.float64)
    peaks = detect_periodic_peaks(gray, min_radius_ratio, k_sigma, max_peaks)
    if not peaks:
        return to_gray(image).copy(), np.ones_like(gray), peaks
    H = notch_filter(gray, peaks, sigma)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * H)))
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8), H, peaks
