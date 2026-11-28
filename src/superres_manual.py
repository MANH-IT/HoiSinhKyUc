"""Phong to anh tu cai dat: noi suy bicubic (Keys 1981) va sieu phan giai
lap chieu nguoc (Iterative Back-Projection, Irani & Peleg 1991).

Khong goi cv2.resize. Noi suy duoc thuc hien tach rieng theo hang/cot
bang ma tran tro trong so (resampling matrix) -> nhanh va de kiem chung.
"""

import numpy as np

from src import dip


def _keys_kernel(x, a=-0.5):
    """Nhan bicubic Keys: W(x) = (a+2)|x|^3 - (a+3)|x|^2 + 1        |x| <= 1
                                  a|x|^3 - 5a|x|^2 + 8a|x| - 4a       1 < |x| < 2"""
    x = np.abs(x)
    out = np.zeros_like(x)
    m1 = x <= 1
    m2 = (x > 1) & (x < 2)
    out[m1] = (a + 2) * x[m1] ** 3 - (a + 3) * x[m1] ** 2 + 1
    out[m2] = a * x[m2] ** 3 - 5 * a * x[m2] ** 2 + 8 * a * x[m2] - 4 * a
    return out


def _resample_matrix(n_in, n_out, a=-0.75):
    """Ma tran M (n_out x n_in) sao cho y = M x. Can tam pixel nhu OpenCV:
    x_src = (x_dst + 0.5) * n_in / n_out - 0.5; bien xu ly bang lap lai pixel."""
    scale = n_in / n_out
    centers = (np.arange(n_out) + 0.5) * scale - 0.5
    base = np.floor(centers).astype(int)
    M = np.zeros((n_out, n_in))
    for k in range(-1, 3):
        idx = base + k
        weight = _keys_kernel(centers - idx, a)
        np.add.at(M, (np.arange(n_out), np.clip(idx, 0, n_in - 1)), weight)
    return M


def bicubic_resize(image, out_h, out_w, a=-0.75):
    """Noi suy bicubic tach bien: I' = M_y . I . M_x^T (tung kenh).
    a = -0.75 trung voi OpenCV INTER_CUBIC; a = -0.5 la gia tri Keys de xuat."""
    array = np.asarray(image)
    src = array.astype(np.float64)
    My = _resample_matrix(src.shape[0], int(out_h), a)
    Mx = _resample_matrix(src.shape[1], int(out_w), a)
    if src.ndim == 2:
        out = My @ src @ Mx.T
    else:
        out = np.einsum("ij,jkc,lk->ilc", My, src, Mx)
    if array.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out


def degrade(image, scale=2, sigma=1.0):
    """Mo hinh suy giam: lam mo Gauss roi lay trung binh khoi scale x scale."""
    src = np.asarray(image, dtype=np.float64)
    size = int(2 * round(3 * sigma) + 1)
    blurred = dip.gaussian_blur_float(src, size=size, sigma=sigma) if sigma > 0 else src
    h, w = (src.shape[0] // scale) * scale, (src.shape[1] // scale) * scale
    blurred = blurred[:h, :w]
    if src.ndim == 2:
        return blurred.reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3))
    return blurred.reshape(h // scale, scale, w // scale, scale, -1).mean(axis=(1, 3))


def ibp_upscale(image, scale=2, iterations=10, step=1.0, sigma=1.0):
    """Iterative Back-Projection:
        X_0     = bicubic(Y)
        X_{n+1} = X_n + step * bicubic( Y - D(X_n) )
    voi D la mo hinh suy giam (mo Gauss + lay mau xuong). Sai so tai do phan
    giai thap duoc "chieu nguoc" len anh lon cho den khi D(X) ~ Y.
    """
    array = np.asarray(image)
    Y = array.astype(np.float64)
    out_h, out_w = Y.shape[0] * scale, Y.shape[1] * scale
    X = bicubic_resize(Y, out_h, out_w)
    for _ in range(int(iterations)):
        error = Y - degrade(X, scale, sigma)
        X = X + step * bicubic_resize(error, out_h, out_w)
    if array.dtype == np.uint8:
        return np.clip(np.rint(X), 0, 255).astype(np.uint8)
    return X
