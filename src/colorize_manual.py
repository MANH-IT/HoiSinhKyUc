"""To mau anh xam bang toi uu hoa co huong dan (Levin, Lischinski & Weiss,
"Colorization using Optimization", SIGGRAPH 2004).

Gia thiet: hai pixel lan can co do sang Y gan nhau thi co mau (U, V) gan
nhau. Nguoi dung chi ve vai net mau (scribble) tren vung da, toc, quan phuc,
nen...; thuat toan lan truyen mau ra toan anh bang cach giai he tuyen tinh
thua:  min_U  sum_r ( U(r) - sum_{s in N(r)} w_rs U(s) )^2
      voi rang buoc U(r) = U_scribble(r) tai cac pixel co net ve.
Trong so w_rs = exp(-(Y(r) - Y(s))^2 / (2 sigma_r^2)), chuan hoa tong = 1.

Do sang Y cua anh goc duoc giu nguyen tuyet doi -> khong lam thay doi
cau truc khuon mat (khac voi mo hinh sinh anh).
"""

import json

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Ma tran RGB -> YUV (BT.601) va nghich dao.
_RGB2YUV = np.array([
    [0.299, 0.587, 0.114],
    [-0.14713, -0.28886, 0.436],
    [0.615, -0.51499, -0.10001],
])
_YUV2RGB = np.linalg.inv(_RGB2YUV)


def bgr_to_yuv(bgr):
    rgb = np.asarray(bgr, dtype=np.float64)[..., ::-1] / 255.0
    return rgb @ _RGB2YUV.T


def yuv_to_bgr(yuv):
    rgb = np.asarray(yuv) @ _YUV2RGB.T
    return np.clip(np.rint(rgb[..., ::-1] * 255.0), 0, 255).astype(np.uint8)


def _affinity_matrix(Y, scribble_mask, window=1, eps=2e-6):
    """Xay ma tran A = I - W (bo cac hang cua pixel co net ve -> hang don vi)."""
    h, w = Y.shape
    n = h * w
    idx = np.arange(n).reshape(h, w)
    pad = np.pad(Y, window, mode="edge")
    pad_idx = np.pad(idx, window, mode="edge")

    # Phuong sai cuc bo trong cua so (2*window+1)^2 -> sigma_r^2.
    shifts = []
    for dy in range(-window, window + 1):
        for dx in range(-window, window + 1):
            shifts.append(pad[window + dy:window + dy + h, window + dx:window + dx + w])
    stack = np.stack(shifts, axis=0)
    variance = stack.var(axis=0) * 0.6
    # Theo ma nguon goc cua Levin: sigma^2 >= -min_s (Y_s - Y_r)^2 / ln(0.01)
    # de lang gieng gan nhat luon co trong so >= 0.01; va sigma^2 >= eps.
    center = (2 * window + 1) ** 2 // 2
    neighbours = np.delete(stack, center, axis=0)
    min_dev = np.min((neighbours - Y[None]) ** 2, axis=0)
    variance = np.maximum(variance, -min_dev / np.log(0.01))
    variance = np.maximum(variance, eps)

    rows, cols, vals = [], [], []
    weights_sum = np.zeros((h, w))
    entries = []
    for dy in range(-window, window + 1):
        for dx in range(-window, window + 1):
            if dy == 0 and dx == 0:
                continue
            neighbour = pad[window + dy:window + dy + h, window + dx:window + dx + w]
            neighbour_idx = pad_idx[window + dy:window + dy + h, window + dx:window + dx + w]
            weight = np.exp(-((neighbour - Y) ** 2) / (2.0 * variance))
            valid = neighbour_idx != idx  # bo lang gieng bi "kep" o bien
            weight = np.where(valid, weight, 0.0)
            weights_sum += weight
            entries.append((neighbour_idx, weight))

    weights_sum = np.maximum(weights_sum, 1e-12)
    free = ~scribble_mask
    for neighbour_idx, weight in entries:
        normalized = weight / weights_sum
        sel = free & (normalized > 0)
        rows.append(idx[sel])
        cols.append(neighbour_idx[sel])
        vals.append(-normalized[sel])
    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(np.ones(n))
    A = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return A


def levin_colorize(gray, scribble_bgr, scribble_mask, window=1):
    """To mau anh xam `gray` (uint8 HxW) tu anh net ve `scribble_bgr` (HxWx3)
    va mat na `scribble_mask` (True tai pixel co net ve). Tra ve anh BGR uint8."""
    gray = np.asarray(gray)
    if gray.ndim == 3:
        raise ValueError("Dau vao phai la anh xam")
    mask = np.asarray(scribble_mask, dtype=bool)
    if not np.any(mask):
        return np.repeat(gray[:, :, None], 3, axis=2)
    Y = gray.astype(np.float64) / 255.0
    scribble_yuv = bgr_to_yuv(scribble_bgr)
    A = _affinity_matrix(Y, mask, window)
    A = A.tocsc()
    out = np.zeros(gray.shape + (3,))
    out[..., 0] = Y
    for channel in (1, 2):
        b = np.where(mask, scribble_yuv[..., channel], 0.0).ravel()
        out[..., channel] = spsolve(A, b).reshape(gray.shape)
    return yuv_to_bgr(out)


# ---------------------------------------------------------------------------
# Net ve (scribble) mo ta bang JSON de tai lap ket qua
# ---------------------------------------------------------------------------
def _draw_disk(canvas, mask, y, x, radius, color):
    h, w = mask.shape
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = (yy - y) ** 2 + (xx - x) ** 2 <= radius * radius
    canvas[y0:y1, x0:x1][disk] = color
    mask[y0:y1, x0:x1][disk] = True


def render_strokes(shape, strokes):
    """Ve cac net (polyline) len canvas. Moi net: {"color": [B,G,R] hoac
    {"rgb": [R,G,B]}, "width": 4, "points": [[x, y], ...]} theo toa do pixel."""
    h, w = shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    for stroke in strokes:
        if "rgb" in stroke:
            color = np.array(stroke["rgb"][::-1], dtype=np.uint8)
        else:
            color = np.array(stroke["color"], dtype=np.uint8)
        radius = max(1, int(stroke.get("width", 4)) // 2)
        points = stroke["points"]
        for (x0, y0), (x1, y1) in zip(points, points[1:] or points):
            steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
            for t in np.linspace(0.0, 1.0, steps):
                _draw_disk(canvas, mask, int(round(y0 + t * (y1 - y0))), int(round(x0 + t * (x1 - x0))), radius, color)
    return canvas, mask


def scribbles_from_rgba(rgba, shape, alpha_threshold=128):
    """Chuyen anh net ve RGBA (vd. tu canvas ve tay tren giao dien) thanh cap
    (scribble_bgr, scribble_mask) dung dinh dang levin_colorize nhan.

    Anh RGBA co the khac kich thuoc anh goc (canvas hien thi thu nho): duoc
    dua ve `shape` bang lay mau lan can gan nhat (giu nguyen mau net, khong
    tron mau o bien). Pixel co alpha >= alpha_threshold la pixel co net.
    """
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("Anh net ve phai co dang (H, W, 4) RGBA")
    h, w = int(shape[0]), int(shape[1])
    src_h, src_w = rgba.shape[:2]
    rows = np.minimum(((np.arange(h) + 0.5) * src_h / h).astype(int), src_h - 1)
    cols = np.minimum(((np.arange(w) + 0.5) * src_w / w).astype(int), src_w - 1)
    resized = rgba[rows[:, None], cols[None, :]]
    mask = resized[:, :, 3].astype(np.int32) >= int(alpha_threshold)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[mask] = resized[:, :, 2::-1][mask].astype(np.uint8)  # RGB -> BGR
    return canvas, mask


def load_strokes(path, scale=1.0):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    strokes = data["strokes"] if isinstance(data, dict) else data
    if scale != 1.0:
        for stroke in strokes:
            stroke["points"] = [[p[0] * scale, p[1] * scale] for p in stroke["points"]]
    return strokes


def scribbles_from_reference(reference_bgr, density=0.01, seed=0, patch=2):
    """Lay mau net ve ngau nhien tu anh mau goc (dung cho thi nghiem dinh luong)."""
    rng = np.random.default_rng(seed)
    h, w = reference_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    count = int(h * w * density / ((2 * patch + 1) ** 2))
    ys = rng.integers(0, h, count)
    xs = rng.integers(0, w, count)
    for y, x in zip(ys, xs):
        mask[max(0, y - patch):y + patch + 1, max(0, x - patch):x + patch + 1] = True
    canvas = np.where(mask[:, :, None], reference_bgr, 0).astype(np.uint8)
    return canvas, mask
