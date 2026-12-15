"""Cai dat thu cong cac thuat toan xu ly anh co ban bang NumPy.

Muc dich: the hien nguyen ly mon Xu ly anh (convolution, median, histogram,
CLAHE, morphology, Sobel) thay vi chi goi API OpenCV. Cac ham loc va morphology
giu dtype cua anh dau vao (uint8, float, bool); rieng convolution va cac ham
gradient tra ve float64 de khong mat thong tin.
"""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


_PADDING_MODES = {
    "constant": "constant",
    "zero": "constant",
    "zeros": "constant",
    "edge": "edge",
    "replicate": "edge",
    "reflect": "reflect",
    "symmetric": "symmetric",
    "wrap": "wrap",
    "circular": "wrap",
}


def _as_float(image):
    return np.asarray(image).astype(np.float64)


def _clip_uint8(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _validate_image(image):
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError("Anh phai la ma tran 2D hoac 3D")
    if array.size == 0 or (array.ndim == 3 and array.shape[2] == 0):
        raise ValueError("Anh khong duoc rong")
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_):
        raise TypeError("Anh phai co dtype so hoac bool")
    return array


def _normalize_padding(padding):
    if padding is None:
        return "reflect"
    key = str(padding).lower()
    if key not in _PADDING_MODES:
        raise ValueError(f"Kieu padding khong ho tro: {padding!r}")
    return _PADDING_MODES[key]


def _validate_kernel(kernel):
    weights = np.asarray(kernel, dtype=np.float64)
    if weights.ndim != 2:
        raise ValueError("Kernel phai la ma tran 2D")
    if weights.size == 0:
        raise ValueError("Kernel khong duoc rong")
    return weights


def _convert_output(values, source, clip=True):
    source = np.asarray(source)
    if np.issubdtype(source.dtype, np.floating):
        return values.astype(source.dtype, copy=False)
    if source.dtype == np.bool_:
        return values >= 0.5
    if source.dtype == np.uint8:
        return _clip_uint8(values)

    info = np.iinfo(source.dtype)
    if clip:
        values = np.clip(values, info.min, info.max)
    return np.rint(values).astype(source.dtype)


def _as_gray(image):
    image = np.asarray(image)
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _per_channel(image, func, *args, **kwargs):
    array = np.asarray(image)
    if array.ndim == 2:
        return func(array, *args, **kwargs)
    channels = [
        func(array[:, :, index], *args, **kwargs)
        for index in range(array.shape[2])
    ]
    return np.stack(channels, axis=2)


def _check_odd(size):
    size = int(size)
    if size < 1:
        raise ValueError("Kich thuoc kernel phai >= 1")
    if size % 2 == 0:
        raise ValueError("Kich thuoc kernel phai la so le")
    return size


def _filter_float(image, kernel, padding="reflect", flip=False):
    """Tich chap 2D thuc su (flip=True) hoac tuong quan (flip=False)."""
    weights = _validate_kernel(kernel)
    if flip:
        weights = weights[::-1, ::-1]

    kh, kw = weights.shape
    top, left = kh // 2, kw // 2
    bottom, right = kh - 1 - top, kw - 1 - left

    array = _as_float(_validate_image(image))
    single = array.ndim == 2
    if single:
        array = array[:, :, None]

    pad = ((top, bottom), (left, right), (0, 0))
    padded = np.pad(array, pad, mode=_normalize_padding(padding))

    height, width = array.shape[:2]
    out = np.zeros_like(array)
    for dy in range(kh):
        for dx in range(kw):
            weight = weights[dy, dx]
            if weight == 0.0:
                continue
            out += padded[dy:dy + height, dx:dx + width, :] * weight

    if single:
        out = out[:, :, 0]
    return out


def _validate_kernel_1d(kernel, name):
    weights = np.asarray(kernel, dtype=np.float64).ravel()
    if weights.size == 0:
        raise ValueError(f"Kernel {name} khong duoc rong")
    return weights


def convolve_separable(image, kx, ky, padding="reflect"):
    """Tich chap tach duoc: ket qua bang convolution(image, np.outer(ky, kx)).

    Nhan 2D K = ky kx^T (vd. Gauss, box, Sobel) cho phep thay 1 luot 2D
    (kh * kw phep nhan/pixel) bang 2 luot 1D (kh + kw phep nhan/pixel):
    luot 1 tich chap theo hang voi kx, luot 2 tich chap theo cot voi ky.
    Dem bien giong _filter_float (dem ca hai truc truoc, cung kieu `padding`),
    ho tro anh xam (H, W) va anh nhieu kenh (H, W, C); tra ve float64.
    """
    wx = _validate_kernel_1d(kx, "kx")[::-1]
    wy = _validate_kernel_1d(ky, "ky")[::-1]
    kh, kw = wy.size, wx.size
    top, left = kh // 2, kw // 2
    bottom, right = kh - 1 - top, kw - 1 - left

    array = _as_float(_validate_image(image))
    single = array.ndim == 2
    if single:
        array = array[:, :, None]

    pad = ((top, bottom), (left, right), (0, 0))
    padded = np.pad(array, pad, mode=_normalize_padding(padding))

    height, width = array.shape[:2]
    # Luot 1: theo hang (truc x) tren toan bo chieu cao da dem.
    rows = np.zeros((padded.shape[0], width, padded.shape[2]))
    for dx in range(kw):
        if wx[dx] != 0.0:
            rows += padded[:, dx:dx + width, :] * wx[dx]
    # Luot 2: theo cot (truc y).
    out = np.zeros_like(array)
    for dy in range(kh):
        if wy[dy] != 0.0:
            out += rows[dy:dy + height, :, :] * wy[dy]

    if single:
        out = out[:, :, 0]
    return out


def convolution(image, kernel, padding="reflect"):
    """Tich chap 2D thuc su (lat kernel), tra ve float64."""
    return _filter_float(image, kernel, padding=padding, flip=True)


def correlation(image, kernel, padding="reflect"):
    """Tuong quan 2D (khong lat kernel), tra ve float64."""
    return _filter_float(image, kernel, padding=padding, flip=False)


def convolve2d(image, kernel, padding="reflect"):
    """Tich chap 2D (lat kernel) tra ve uint8."""
    return _clip_uint8(convolution(image, kernel, padding=padding))


def filter2d(image, kernel, padding="reflect"):
    """Tuong quan 2D (khong lat kernel) tra ve uint8, giong cv2.filter2D."""
    return _clip_uint8(correlation(image, kernel, padding=padding))


def box_kernel(size):
    size = _check_odd(size)
    return np.full((size, size), 1.0 / (size * size), dtype=np.float64)


def gaussian_kernel_1d(kernel_size=5, sigma=1.0):
    """Vector Gauss 1D chuan hoa (tong = 1); nhan 2D = np.outer(g, g)."""
    kernel_size = _check_odd(kernel_size)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma phai > 0")

    axis = np.arange(kernel_size, dtype=np.float64) - (kernel_size - 1) / 2.0
    gauss = np.exp(-(axis ** 2) / (2.0 * sigma ** 2))
    gauss /= gauss.sum()
    return gauss


def gaussian_kernel(kernel_size=5, sigma=1.0, *, size=None):
    if size is not None:
        kernel_size = size
    gauss = gaussian_kernel_1d(kernel_size, sigma)
    return np.outer(gauss, gauss)


def gaussian_filter(image, kernel_size=5, sigma=1.0, padding="reflect", *, size=None):
    if size is not None:
        kernel_size = size
    gauss = gaussian_kernel_1d(kernel_size, sigma)
    values = convolve_separable(image, gauss, gauss, padding=padding)
    return _convert_output(values, image, clip=True)


def gaussian_blur(image, size=5, sigma=1.0, *, kernel_size=None):
    if kernel_size is not None:
        size = kernel_size
    return gaussian_filter(image, kernel_size=size, sigma=sigma)


def gaussian_blur_float(image, size=5, sigma=1.0, padding="reflect", *, kernel_size=None):
    if kernel_size is not None:
        size = kernel_size
    gauss = gaussian_kernel_1d(size, sigma)
    return convolve_separable(image, gauss, gauss, padding=padding)


def box_blur(image, size=3, *, kernel_size=None):
    if kernel_size is not None:
        size = kernel_size
    size = _check_odd(size)
    ones = np.full(size, 1.0 / size)
    return _clip_uint8(convolve_separable(image, ones, ones))


def median_filter(image, kernel_size=3, padding="edge", *, size=None):
    if size is not None:
        kernel_size = size
    kernel_size = _check_odd(kernel_size)
    radius = kernel_size // 2

    array = _validate_image(image)
    single = array.ndim == 2
    if single:
        array = array[:, :, None]

    pad = ((radius, radius), (radius, radius), (0, 0))
    padded = np.pad(array, pad, mode=_normalize_padding(padding))
    windows = sliding_window_view(padded, (kernel_size, kernel_size), axis=(0, 1))
    medians = np.median(windows, axis=(-2, -1))

    if single:
        medians = medians[:, :, 0]
    return _convert_output(medians, image, clip=True)


def histogram(image):
    gray = _as_gray(image)
    return np.bincount(gray.ravel(), minlength=256).astype(np.int64)


def _equalize_gray(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return gray.copy()

    cdf = np.cumsum(hist)
    cdf_min = cdf[hist > 0][0]
    denominator = total - cdf_min
    if denominator <= 0:
        return gray.copy()

    lut = np.clip((cdf - cdf_min) / denominator * 255.0, 0, 255)
    return _clip_uint8(lut[gray])


def _equalize_non_uint8(array):
    if np.issubdtype(array.dtype, np.floating):
        minimum = float(np.nanmin(array))
        maximum = float(np.nanmax(array))
    else:
        info = np.iinfo(array.dtype)
        minimum, maximum = float(info.min), float(info.max)

    if maximum <= minimum:
        return array.copy()

    scaled = (array.astype(np.float64) - minimum) / (maximum - minimum) * 255.0
    equalized = histogram_equalization(_clip_uint8(scaled))
    restored = equalized.astype(np.float64) / 255.0 * (maximum - minimum) + minimum

    if np.issubdtype(array.dtype, np.floating):
        return restored.astype(array.dtype)
    info = np.iinfo(array.dtype)
    return np.clip(np.rint(restored), info.min, info.max).astype(array.dtype)


def histogram_equalization(image):
    """Can bang histogram. Anh mau: can bang kenh V trong HSV."""
    array = _validate_image(image)
    if array.dtype != np.uint8:
        return _equalize_non_uint8(array)
    if array.ndim == 2:
        return _equalize_gray(array)

    hsv = cv2.cvtColor(array, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = _equalize_gray(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _tile_luts(gray, clip_limit, tile_grid):
    height, width = gray.shape
    tiles_y, tiles_x = tile_grid
    tiles_y = max(1, int(tiles_y))
    tiles_x = max(1, int(tiles_x))

    row_edges = np.linspace(0, height, tiles_y + 1).astype(int)
    col_edges = np.linspace(0, width, tiles_x + 1).astype(int)

    luts = np.zeros((tiles_y, tiles_x, 256), dtype=np.float64)
    for i in range(tiles_y):
        for j in range(tiles_x):
            tile = gray[row_edges[i]:row_edges[i + 1], col_edges[j]:col_edges[j + 1]]
            if tile.size == 0:
                luts[i, j] = np.arange(256)
                continue

            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            limit = max(1.0, float(clip_limit) * tile.size / 256.0)
            clipped = np.minimum(hist, limit)
            excess = hist.sum() - clipped.sum()
            if excess > 0:
                clipped += excess / 256.0

            cdf = np.cumsum(clipped)
            total = cdf[-1]
            if total <= 0:
                luts[i, j] = np.arange(256)
            else:
                luts[i, j] = np.clip(cdf / total * 255.0, 0, 255)
    return luts


def _clahe_gray(gray, clip_limit=2.0, tile_grid=(8, 8)):
    height, width = gray.shape
    tiles_y, tiles_x = max(1, int(tile_grid[0])), max(1, int(tile_grid[1]))
    luts = _tile_luts(gray, clip_limit, (tiles_y, tiles_x))

    gy = (np.arange(height) + 0.5) * tiles_y / height - 0.5
    gx = (np.arange(width) + 0.5) * tiles_x / width - 0.5

    y0 = np.floor(gy).astype(int)
    x0 = np.floor(gx).astype(int)
    wy = np.clip(gy - y0, 0.0, 1.0)
    wx = np.clip(gx - x0, 0.0, 1.0)

    y0c = np.clip(y0, 0, tiles_y - 1)
    x0c = np.clip(x0, 0, tiles_x - 1)
    y1c = np.clip(y0 + 1, 0, tiles_y - 1)
    x1c = np.clip(x0 + 1, 0, tiles_x - 1)

    Y0 = y0c[:, None]
    Y1 = y1c[:, None]
    X0 = x0c[None, :]
    X1 = x1c[None, :]
    WY = wy[:, None]
    WX = wx[None, :]
    index = gray.astype(int)

    v00 = luts[Y0, X0, index]
    v01 = luts[Y0, X1, index]
    v10 = luts[Y1, X0, index]
    v11 = luts[Y1, X1, index]

    out = (
        v00 * (1 - WY) * (1 - WX)
        + v01 * (1 - WY) * WX
        + v10 * WY * (1 - WX)
        + v11 * WY * WX
    )
    return _clip_uint8(out)


def clahe(image, clip_limit=2.0, tile_grid=(8, 8)):
    """CLAHE thu cong. Anh mau: ap dung tren kenh L cua LAB."""
    array = np.asarray(image)
    if array.ndim == 2:
        return _clahe_gray(array, clip_limit, tile_grid)

    lab = cv2.cvtColor(array, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _clahe_gray(lab[:, :, 0], clip_limit, tile_grid)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


_SOBEL_X = np.array(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    dtype=np.float64,
)
_SOBEL_Y = _SOBEL_X.T.copy()
# Sobel tach duoc: _SOBEL_X = outer([1, 2, 1], [-1, 0, 1]).
_SOBEL_SMOOTH = np.array([1.0, 2.0, 1.0])
_SOBEL_DIFF = np.array([-1.0, 0.0, 1.0])


def sobel_gradients(image, padding="reflect"):
    """Tra ve (gx, gy) float64, giong cv2.Sobel voi ksize=3 (CV_64F)."""
    gray = _as_float(_as_gray(image))
    # Tuong quan voi K = tich chap voi K lat -> dao nguoc vector 1D.
    gx = convolve_separable(gray, _SOBEL_DIFF[::-1], _SOBEL_SMOOTH[::-1], padding=padding)
    gy = convolve_separable(gray, _SOBEL_SMOOTH[::-1], _SOBEL_DIFF[::-1], padding=padding)
    return gx, gy


def sobel_magnitude(image, padding="reflect"):
    gx, gy = sobel_gradients(image, padding=padding)
    return _clip_uint8(np.sqrt(gx ** 2 + gy ** 2))


def sobel_edge_detection(image, normalize=True, return_gradients=False, padding="reflect"):
    """Do bien Sobel; normalize=True tra uint8 0..255, nguoc lai tra float64."""
    array = _validate_image(image)
    gx, gy = sobel_gradients(array, padding=padding)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    if normalize:
        peak = float(magnitude.max()) if magnitude.size else 0.0
        if peak > 0:
            magnitude = magnitude / peak * 255.0
        result = _clip_uint8(magnitude)
    else:
        result = magnitude.astype(np.float64, copy=False)

    if return_gradients:
        return gx, gy, result
    return result


def _as_structure(kernel):
    if np.ndim(kernel) == 0:
        size = int(kernel)
        if size < 1:
            raise ValueError("Kich thuoc kernel phai >= 1")
        return np.ones((size, size), dtype=bool)

    structure = np.asarray(kernel)
    if structure.ndim != 2 or structure.size == 0:
        raise ValueError("Kernel morphology phai la ma tran 2D khac rong")
    structure = structure != 0
    if not structure.any():
        raise ValueError("Kernel morphology phai co it nhat mot phan tu khac 0")
    return structure


def _morph_gray(gray, structure, mode, iterations, padding="edge"):
    array = _as_float(gray)
    structure = _as_structure(structure)
    kh, kw = structure.shape
    top, left = kh // 2, kw // 2
    pad = ((top, kh - 1 - top), (left, kw - 1 - left))
    padding = _normalize_padding(padding)

    out = array
    for _ in range(max(1, int(iterations))):
        padded = np.pad(out, pad, mode=padding)
        windows = sliding_window_view(padded, (kh, kw))
        if mode == "dilate":
            selected = np.where(structure[None, None, :, :], windows, -np.inf)
            out = selected.max(axis=(-2, -1))
        else:
            selected = np.where(structure[None, None, :, :], windows, np.inf)
            out = selected.min(axis=(-2, -1))
    return out


def _morph(image, kernel, mode, iterations, padding="edge"):
    array = _validate_image(image)
    structure = _as_structure(kernel)
    values = _per_channel(
        array,
        lambda channel: _morph_gray(
            channel, structure, mode, iterations, padding
        ),
    )
    return _convert_output(values, array, clip=True)


def erosion(image, kernel_size=3, iterations=1, padding="edge"):
    return _morph(image, kernel_size, "erode", iterations, padding)


def dilation(image, kernel_size=3, iterations=1, padding="edge"):
    return _morph(image, kernel_size, "dilate", iterations, padding)


def erode(image, kernel=3, iterations=1):
    return erosion(image, kernel_size=kernel, iterations=iterations)


def dilate(image, kernel=3, iterations=1):
    return dilation(image, kernel_size=kernel, iterations=iterations)


def opening(image, kernel=3, iterations=1):
    return dilation(
        erosion(image, kernel_size=kernel, iterations=iterations),
        kernel_size=kernel,
        iterations=iterations,
    )


def closing(image, kernel=3, iterations=1):
    return erosion(
        dilation(image, kernel_size=kernel, iterations=iterations),
        kernel_size=kernel,
        iterations=iterations,
    )


def morphological_gradient(image, kernel=3):
    array = _validate_image(image)
    values = _as_float(dilation(array, kernel_size=kernel)) - _as_float(
        erosion(array, kernel_size=kernel)
    )
    return _convert_output(values, array, clip=True)


def top_hat(image, kernel=3):
    array = _validate_image(image)
    values = _as_float(array) - _as_float(opening(array, kernel))
    return _convert_output(values, array, clip=True)


def black_hat(image, kernel=3):
    array = _validate_image(image)
    values = _as_float(closing(array, kernel)) - _as_float(array)
    return _convert_output(values, array, clip=True)
