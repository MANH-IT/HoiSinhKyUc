"""Thuat toan inpainting tu cai bang NumPy/heapq, khong goi cv2.

Tai lieu tham khao:
- Alexandru Telea, "An Image Inpainting Technique Based on the Fast Marching
  Method", Journal of Graphic Tools 9(1), 2004.
- Antonio Criminisi, Patrick Perez, Kentaro Toyama, "Region Filling and
  Object Removal by Exemplar-Based Image Inpainting", IEEE Transactions on
  Image Processing 13(9), 2004.
- Khuechech tan nhiet / phuong trinh Laplace, Joseph Fourier, "Theorie
  analytique de la chaleur", 1822 (moc so sanh don gian).
"""

import heapq
import math

import numpy as np

KNOWN = 0
BAND = 1
INSIDE = 2

_NEIGHBORS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _prepare(image, mask):
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError("Anh phai la anh xam (H,W) hoac mau (H,W,C)")
    binary = np.asarray(mask)
    if binary.ndim == 3:
        binary = np.max(binary, axis=2)
    if binary.shape != array.shape[:2]:
        raise ValueError("Mask phai cung kich thuc voi anh")
    return array, array.astype(np.float64), binary > 0


def _restore(values, source):
    if np.issubdtype(source.dtype, np.integer):
        info = np.iinfo(source.dtype)
        return np.clip(np.rint(values), info.min, info.max).astype(source.dtype)
    return values.astype(source.dtype, copy=False)


def _eikonal_candidate(y, x, time, state):
    """Giai |grad T| = 1 bang cong thuc 1D cho 2 truc ke nhau."""
    vertical = [
        time[ny, nx]
        for ny, nx in ((y - 1, x), (y + 1, x))
        if 0 <= ny < time.shape[0] and 0 <= nx < time.shape[1] and state[ny, nx] == KNOWN
    ]
    horizontal = [
        time[ny, nx]
        for ny, nx in ((y, x - 1), (y, x + 1))
        if 0 <= ny < time.shape[0] and 0 <= nx < time.shape[1] and state[ny, nx] == KNOWN
    ]
    a = min(vertical) if vertical else np.inf
    b = min(horizontal) if horizontal else np.inf
    if np.isinf(a) and np.isinf(b):
        return np.inf
    if np.isinf(a):
        return b + 1.0
    if np.isinf(b):
        return a + 1.0
    difference = abs(a - b)
    if difference >= 1.0:
        return min(a, b) + 1.0
    return 0.5 * (a + b + np.sqrt(2.0 - difference * difference))


def _time_gradient(time, state, y, x):
    height, width = time.shape
    gy = 0.0
    gx = 0.0
    if y > 0 and y + 1 < height and state[y - 1, x] == KNOWN and state[y + 1, x] == KNOWN:
        gy = (time[y + 1, x] - time[y - 1, x]) * 0.5
    elif y > 0 and state[y - 1, x] == KNOWN:
        gy = time[y, x] - time[y - 1, x]
    elif y + 1 < height and state[y + 1, x] == KNOWN:
        gy = time[y + 1, x] - time[y, x]
    if x > 0 and x + 1 < width and state[y, x - 1] == KNOWN and state[y, x + 1] == KNOWN:
        gx = (time[y, x + 1] - time[y, x - 1]) * 0.5
    elif x > 0 and state[y, x - 1] == KNOWN:
        gx = time[y, x] - time[y, x - 1]
    elif x + 1 < width and state[y, x + 1] == KNOWN:
        gx = time[y, x + 1] - time[y, x]
    norm = np.hypot(gy, gx)
    if norm <= 1e-12:
        return 0.0, 0.0
    return gy / norm, gx / norm


def _image_gradient(image, state, y, x, channels):
    height, width = image.shape[:2]
    gradient_y = np.zeros(channels, dtype=np.float64)
    gradient_x = np.zeros(channels, dtype=np.float64)
    if y > 0 and y + 1 < height and state[y - 1, x] == KNOWN and state[y + 1, x] == KNOWN:
        gradient_y += (image[y + 1, x] - image[y - 1, x]) * 0.5
    elif y > 0 and state[y - 1, x] == KNOWN:
        gradient_y += image[y, x] - image[y - 1, x]
    elif y + 1 < height and state[y + 1, x] == KNOWN:
        gradient_y += image[y + 1, x] - image[y, x]
    if x > 0 and x + 1 < width and state[y, x - 1] == KNOWN and state[y, x + 1] == KNOWN:
        gradient_x += (image[y, x + 1] - image[y, x - 1]) * 0.5
    elif x > 0 and state[y, x - 1] == KNOWN:
        gradient_x += image[y, x] - image[y, x - 1]
    elif x + 1 < width and state[y, x + 1] == KNOWN:
        gradient_x += image[y, x + 1] - image[y, x]
    return gradient_y, gradient_x


_K, _B, _I = 0, 1, 2
_FMM_INF = 1.0e6


def _dilate4(binary):
    """Gian no 3x3 cho mask nhi phan (NumPy thuan)."""
    padded = np.pad(binary, 1, mode="constant")
    out = np.zeros_like(binary)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy:dy + binary.shape[0], dx:dx + binary.shape[1]]
    return out


def _solve_eikonal(T, flags, y1, x1, y2, x2):
    """Nghiem cua |grad T| = 1 tu hai lang gieng vuong goc (cong thuc Telea)."""
    h, w = T.shape
    if not (0 <= y1 < h and 0 <= x1 < w and 0 <= y2 < h and 0 <= x2 < w):
        return _FMM_INF
    t1 = T[y1, x1] if flags[y1, x1] != _I else _FMM_INF
    t2 = T[y2, x2] if flags[y2, x2] != _I else _FMM_INF
    if t1 < _FMM_INF and t2 < _FMM_INF:
        d = 2.0 - (t1 - t2) ** 2
        if d > 0.0:
            r = math.sqrt(d)
            s = (t1 + t2 - r) / 2.0
            if s >= t1 and s >= t2:
                return s
            s += r
            if s >= t1 and s >= t2:
                return s
        return _FMM_INF
    if t1 < _FMM_INF:
        return 1.0 + t1
    if t2 < _FMM_INF:
        return 1.0 + t2
    return _FMM_INF


def _grad_T(T, flags, y, x):
    """Gradient cua ham khoang cach T tai (y, x) (phap tuyen cua bien song)."""
    h, w = T.shape
    gy = gx = 0.0
    up = flags[y - 1, x] != _I if y > 0 else False
    dn = flags[y + 1, x] != _I if y < h - 1 else False
    lf = flags[y, x - 1] != _I if x > 0 else False
    rt = flags[y, x + 1] != _I if x < w - 1 else False
    if up and dn:
        gy = (T[y + 1, x] - T[y - 1, x]) * 0.5
    elif dn:
        gy = T[y + 1, x] - T[y, x]
    elif up:
        gy = T[y, x] - T[y - 1, x]
    if lf and rt:
        gx = (T[y, x + 1] - T[y, x - 1]) * 0.5
    elif rt:
        gx = T[y, x + 1] - T[y, x]
    elif lf:
        gx = T[y, x] - T[y, x - 1]
    return gy, gx


def _inpaint_point(img, T, flags, y, x, offsets, radius, use_gradient=False):
    """Uoc luong I(p) = sum_q w(p,q) [I(q) + grad I(q) . (p - q)] / sum_q w(p,q)
    voi w = dir * dst * lev (Telea 2004, phuong trinh 6-8).

    dir = |<p - q, N(p)>| / |p - q|  (N = grad T: huong phap tuyen cua song)
    dst = 1 / |p - q|^3                (nhu ban cai dat tham chieu cua OpenCV)
    lev = 1 / (1 + |T(q) - T(p)|)
    use_gradient=False bo so hang ngoai suy grad I (thi nghiem cho thay so hang
    nay gay vuot dinh tren vet xuoc mong, PSNR giam ~2-3 dB)."""
    h, w = T.shape
    oy, ox = offsets[:, 0], offsets[:, 1]
    qy, qx = y + oy, x + ox
    inside = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
    qy, qx, ry, rx = qy[inside], qx[inside], -oy[inside], -ox[inside]  # r = p - q
    known = flags[qy, qx] != _I
    if not np.any(known):
        return None
    qy, qx, ry, rx = qy[known], qx[known], ry[known], rx[known]

    ny, nx = _grad_T(T, flags, y, x)
    dist2 = ry * ry + rx * rx
    dist = np.sqrt(dist2)
    w_dir = np.abs((ry * ny + rx * nx) / dist)
    w_dir = np.where(w_dir == 0.0, 1e-6, w_dir)
    w_dst = 1.0 / (dist2 * dist)                          # d0 = 1
    w_lev = 1.0 / (1.0 + np.abs(T[qy, qx] - T[y, x]))     # T0 = 1
    weight = w_dir * w_dst * w_lev
    vals = img[qy, qx]                                     # (n, c)
    if not use_gradient:
        return (weight[:, None] * vals).sum(axis=0) / weight.sum()

    # Gradient anh tai q bang sai phan, chi dung lang gieng da biet.
    def _known(yy, xx):
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yy_c, xx_c = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
        return ok & (flags[yy_c, xx_c] != _I), yy_c, xx_c

    ok_d, yd, xd = _known(qy + 1, qx)
    ok_u, yu, xu = _known(qy - 1, qx)
    ok_r, yr, xr = _known(qy, qx + 1)
    ok_l, yl, xl = _known(qy, qx - 1)
    gy = np.where((ok_d & ok_u)[:, None], (img[yd, xd] - img[yu, xu]) * 0.5,
                  np.where(ok_d[:, None], img[yd, xd] - vals,
                           np.where(ok_u[:, None], vals - img[yu, xu], 0.0)))
    gx = np.where((ok_r & ok_l)[:, None], (img[yr, xr] - img[yl, xl]) * 0.5,
                  np.where(ok_r[:, None], img[yr, xr] - vals,
                           np.where(ok_l[:, None], vals - img[yl, xl], 0.0)))
    estimate = vals + gy * ry[:, None] + gx * rx[:, None]
    return (weight[:, None] * estimate).sum(axis=0) / weight.sum()


def fmm_inpaint(image, mask, radius=3, use_gradient=False):
    """Va anh bang Fast Marching Method (Telea 2004).

    Vung can va Omega duoc lap day tu bien vao trong theo thu tu tang dan cua
    khoang cach T (nghiem phuong trinh Eikonal |grad T| = 1). Moi pixel moi
    duoc uoc luong tu cac pixel da biet trong ban kinh `radius`.
    Tra ve anh cung dtype va kich thuoc voi anh vao.
    """
    array = np.asarray(image)
    binary = np.asarray(mask) > 0
    if binary.ndim == 3:
        binary = binary[:, :, 0]
    if binary.shape != array.shape[:2]:
        raise ValueError("Mask phai cung kich thuoc voi anh")
    if not np.any(binary):
        return array.copy()

    img = array.astype(np.float64)
    single = img.ndim == 2
    if single:
        img = img[:, :, None]
    h, w = binary.shape

    flags = np.where(binary, _I, _K).astype(np.int8)
    T = np.where(binary, _FMM_INF, 0.0)
    # Dai bien ban dau: pixel da biet nam ke vung hong.
    grown = _dilate4(binary)
    band = grown & ~binary
    flags[band] = _B
    heap = [(0.0, int(y), int(x)) for y, x in zip(*np.nonzero(band))]
    heapq.heapify(heap)

    r = int(radius)
    grid = np.mgrid[-r:r + 1, -r:r + 1].reshape(2, -1).T
    offsets = grid[(grid[:, 0] ** 2 + grid[:, 1] ** 2 <= r * r) & np.any(grid != 0, axis=1)]

    neighbours = ((-1, 0), (0, -1), (1, 0), (0, 1))
    while heap:
        _, y, x = heapq.heappop(heap)
        if flags[y, x] == _K:
            continue
        flags[y, x] = _K
        for dy, dx in neighbours:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or flags[ny, nx] != _I:
                continue
            t = min(
                _solve_eikonal(T, flags, ny - 1, nx, ny, nx - 1),
                _solve_eikonal(T, flags, ny + 1, nx, ny, nx + 1),
                _solve_eikonal(T, flags, ny - 1, nx, ny, nx + 1),
                _solve_eikonal(T, flags, ny + 1, nx, ny, nx - 1),
            )
            T[ny, nx] = t
            value = _inpaint_point(img, T, flags, ny, nx, offsets, r, use_gradient)
            if value is not None:
                img[ny, nx] = value
            flags[ny, nx] = _B
            heapq.heappush(heap, (t, ny, nx))

    out = img[:, :, 0] if single else img
    if array.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out.astype(array.dtype)


def _neighbor_any(mask):
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
    )


def _gradient_field(values):
    padded = np.pad(values, 1, mode="edge")
    gy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5
    gx = (padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5
    return gx, gy


def exemplar_inpaint(image, mask, patch_size=9, search_radius=15, alpha=0.225):
    """Criminisi 2004: uu tien P(p) = C(p) . D(p), D = |gradI_perp . n| / alpha.

    Cong thuc chinh:
      D(p) = |(-grad_y I, grad_x I) . n_p| / alpha
      P(p) = C(p) . D(p)
      q* = argmin_q SSD(I_patch(p), I_patch(q)) tren cac patch q hop le
      C(p') = C(p) cho cac pixel p' duoc dien vao tu patch q*.

    SSD duoc tinh vector hoa tren mot cua so tim kiem gioi han boi
    search_radius de chay duoc tren CPU.

    Criminisi, Perez, Toyama, IEEE TIP 13(9), 2004.
    """
    source, image_float, unknown = _prepare(image, mask)
    if not np.any(unknown):
        return source.copy()

    height, width = image_float.shape[:2]
    channels = 1 if image_float.ndim == 2 else image_float.shape[2]
    working = image_float.reshape(height, width, channels).copy()
    known = ~unknown
    confidence = known.astype(np.float64)
    patch_size = max(3, int(patch_size) | 1)
    half = patch_size // 2
    radius = max(patch_size, int(search_radius))
    padded = np.pad(working, ((half, half), (half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (patch_size, patch_size), axis=(0, 1)
    )
    padded_known = np.pad(known, half, mode="constant", constant_values=False)
    known_windows = np.lib.stride_tricks.sliding_window_view(
        padded_known, (patch_size, patch_size), axis=(0, 1)
    )
    valid_windows = np.all(known_windows, axis=(-2, -1))

    while np.any(unknown):
        front = unknown & _neighbor_any(known)
        if not np.any(front):
            working = diffusion_inpaint(
                working.reshape(image_float.shape), unknown, iterations=25
            ).astype(np.float64).reshape(height, width, channels)
            break

        gx, gy = _gradient_field(working.mean(axis=2))
        ngx, ngy = _gradient_field(known.astype(np.float64))
        norm = np.hypot(ngx, ngy)
        safe_norm = np.where(norm > 1e-12, norm, 1.0)
        data = np.abs(-gy * ngx / safe_norm + gx * ngy / safe_norm) / alpha
        padded_confidence = np.pad(confidence, half, mode="constant", constant_values=0.0)
        confidence_windows = np.lib.stride_tricks.sliding_window_view(
            padded_confidence, (patch_size, patch_size), axis=(0, 1)
        )
        patch_confidence = np.mean(confidence_windows, axis=(-2, -1))
        priority = np.where(front, patch_confidence * data, -np.inf)
        position = np.unravel_index(np.argmax(priority), priority.shape)
        py, px = int(position[0]), int(position[1])
        target_confidence = float(patch_confidence[py, px])

        y0, y1 = max(0, py - radius), min(height, py + radius + 1)
        x0, x1 = max(0, px - radius), min(width, px + radius + 1)
        candidates = windows[y0:y1, x0:x1]
        candidates_valid = valid_windows[y0:y1, x0:x1]

        target = windows[py, px]
        target_valid = known_windows[py, px]
        difference = candidates - target
        count = max(1, int(np.count_nonzero(target_valid)) * channels)
        scores = np.sum(
            np.sum(difference * difference * target_valid, axis=(-1, -2)), axis=-1
        ) / count
        scores = np.where(candidates_valid, scores, np.inf)

        if not np.any(np.isfinite(scores)):
            working = diffusion_inpaint(
                working.reshape(image_float.shape), unknown, iterations=25
            ).astype(np.float64).reshape(height, width, channels)
            break

        local_index = np.unravel_index(np.argmin(scores), scores.shape)
        qy, qx = y0 + int(local_index[0]), x0 + int(local_index[1])
        source_patch = windows[qy, qx]
        offsets_y, offsets_x = np.nonzero(~known_windows[py, px])
        copied = 0
        for oy, ox in zip(offsets_y, offsets_x):
            ty, tx = py + oy - half, px + ox - half
            sy, sx = qy + oy - half, qx + ox - half
            if 0 <= ty < height and 0 <= tx < width and 0 <= sy < height and 0 <= sx < width:
                working[ty, tx] = source_patch[:, oy, ox]
                confidence[ty, tx] = target_confidence
                known[ty, tx] = True
                unknown[ty, tx] = False
                copied += 1
        if copied == 0:
            unknown[py, px] = False
            known[py, px] = True

    result = working.reshape(image_float.shape)
    return _restore(result, source)


def diffusion_inpaint(image, mask, iterations=300):  # Chan & Shen 2002, harmonic inpainting
    """Khuechech tan nhiet / harmonic: dI/dt = lap(I), lap(I)=0 o trang thai on dinh.

    Cong thuc cap nhat Jacobi:
      I_{t+1}(p) = (1/4) [I_t(p+ey) + I_t(p-ey) + I_t(p+ex) + I_t(p-ex)]
    chi cap nhat tren mask; bien duoc xu ly bang padding edge.

    Fourier, "Theorie analytique de la chaleur", 1822 (moc so sanh don gian).
    """
    source, working, unknown = _prepare(image, mask)
    if not np.any(unknown):
        return source.copy()

    flat = working.reshape(working.shape[0], working.shape[1], -1)
    for _ in range(max(1, int(iterations))):
        padded = np.pad(flat, ((1, 1), (1, 1), (0, 0)), mode="edge")
        average = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        ) * 0.25
        flat[unknown] = average[unknown]
    return _restore(flat.reshape(working.shape), source)
