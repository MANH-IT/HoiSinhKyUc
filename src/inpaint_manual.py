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


def fmm_inpaint(image, mask, radius=5):
    """Telea 2004: shrani se Fast Marching Method (Eikonal |grad T| = 1).

    Cong thuc chinh:
      T(p) = giai (max(T(p)-T(a),0))^2 + (max(T(p)-T(b),0))^2 = 1
      I(p) = sum_q w(q,p) [I(q) + gradI(q).(p-q)] / sum_q w(q,p)
      w(q,p) = w_dir . w_dst . w_lev
      w_dir = ((p-q).gradT(q)) / |p-q|,  w_dst = 1/|p-q|,
      w_lev = 1 / (|T(p)-T(q)| + eps),  |p-q| <= radius.

    Ba trang thai KNOWN/BAND/INSIDE duoc luu trong mang state; hang doi uu
    tien la heapq theo T. Anh xam va anh mau (moi kenh mot lan) deu ho tro.

    Telea, Journal of Graphic Tools 9(1), 2004.
    """
    source, image_float, unknown = _prepare(image, mask)
    if not np.any(unknown):
        return source.copy()

    height, width = unknown.shape
    channels = 1 if image_float.ndim == 2 else image_float.shape[2]
    working = image_float.reshape(height, width, channels).copy()

    time = np.full((height, width), np.inf, dtype=np.float64)
    state = np.full((height, width), INSIDE, dtype=np.int8)
    state[~unknown] = KNOWN
    time[~unknown] = 0.0

    heap = []
    for y, x in np.argwhere(unknown):
        adjacent = any(
            0 <= y + dy < height and 0 <= x + dx < width and state[y + dy, x + dx] == KNOWN
            for dy, dx in _NEIGHBORS_4
        )
        if adjacent:
            state[y, x] = BAND
            time[y, x] = 0.0
            heap.append((0.0, int(y), int(x)))
    heapq.heapify(heap)

    radius = max(1, int(radius))
    while heap:
        current, y, x = heapq.heappop(heap)
        if state[y, x] != BAND or current != time[y, x]:
            continue

        total_weight = 0.0
        total_value = np.zeros(channels, dtype=np.float64)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        for qy in range(y0, y1):
            for qx in range(x0, x1):
                if state[qy, qx] != KNOWN or (qy == y and qx == x):
                    continue
                dy, dx = y - qy, x - qx
                distance = np.hypot(dy, dx)
                if distance <= 1e-12 or distance > radius:
                    continue
                ny, nx = _time_gradient(time, state, qy, qx)
                direction = (dy * ny + dx * nx) / distance
                if direction <= 0.0:
                    continue
                gradient_y, gradient_x = _image_gradient(working, state, qy, qx, channels)
                level = 1.0 / (abs(time[y, x] - time[qy, qx]) + 1e-8)
                weight = direction * (1.0 / distance) * level
                total_weight += weight
                total_value += weight * (working[qy, qx] + gradient_y * dy + gradient_x * dx)

        if total_weight > 0.0:
            working[y, x] = total_value / total_weight
        else:
            known = []
            for dy, dx in _NEIGHBORS_4:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and state[ny, nx] == KNOWN:
                    known.append(working[ny, nx])
            if known:
                working[y, x] = np.mean(known, axis=0)

        state[y, x] = KNOWN
        for dy, dx in _NEIGHBORS_4:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width) or state[ny, nx] != INSIDE:
                continue
            candidate = _eikonal_candidate(ny, nx, time, state)
            if candidate < time[ny, nx]:
                time[ny, nx] = candidate
                state[ny, nx] = BAND
                heapq.heappush(heap, (candidate, ny, nx))

    result = working.reshape(image_float.shape)
    return _restore(result, source)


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


def diffusion_inpaint(image, mask, iterations=300):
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
