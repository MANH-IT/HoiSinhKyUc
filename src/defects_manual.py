"""Phat hien khuyet diem tu cai dat (bo loc hinh dang theo do thuon dai va do dac).

- detect_defects_manual: phat hien vet xuoc/vet bui bang hinh thai hoc
  (black-hat / top-hat tu src.dip), nguong thich nghi va loc thanh phan
  lien thong tu cai dat.
- fmm_inpaint: thuat toan Telea (2004) "An Image Inpainting Technique Based
  on the Fast Marching Method", J. Graphics Tools 9(1).
- diffusion_inpaint: va bang khuech tan dieu hoa (giai phuong trinh Laplace
  lap Jacobi), dung lam moc so sanh.

Chi dung NumPy va heapq; khong goi cv2.inpaint.
"""

from collections import deque

import numpy as np

from src import dip
from src.filters_manual import to_gray



# ---------------------------------------------------------------------------
# Phat hien khuyet diem
# ---------------------------------------------------------------------------
def label_components(mask, connectivity=8):
    """Gan nhan thanh phan lien thong bang BFS. Tra ve (labels, sizes)."""
    binary = np.asarray(mask) > 0
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    if connectivity == 8:
        steps = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    sizes = [0]
    current = 0
    for y0, x0 in zip(*np.nonzero(binary)):
        if labels[y0, x0]:
            continue
        current += 1
        labels[y0, x0] = current
        queue = deque([(y0, x0)])
        count = 0
        while queue:
            y, x = queue.popleft()
            count += 1
            for dy, dx in steps:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and binary[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = current
                    queue.append((ny, nx))
        sizes.append(count)
    return labels, np.array(sizes, dtype=np.int64)


def _shape_features(labels, count):
    """Dac trung hinh dang cho tung thanh phan lien thong:
    - elongation = canh dai / canh ngan cua hop bao
    - extent     = dien tich / dien tich hop bao (vet xuoc cheo, giao nhau -> nho)"""
    elong = np.zeros(count + 1)
    extent = np.ones(count + 1)
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    order = np.argsort(lab, kind="stable")
    lab, ys, xs = lab[order], ys[order], xs[order]
    bounds = np.searchsorted(lab, np.arange(1, count + 2))
    for k in range(1, count + 1):
        a, b = bounds[k - 1], bounds[k]
        if a == b:
            continue
        h = ys[a:b].max() - ys[a:b].min() + 1
        w = xs[a:b].max() - xs[a:b].min() + 1
        elong[k] = max(h, w) / max(1, min(h, w))
        extent[k] = (b - a) / float(h * w)
    return elong, extent


def detect_defects_manual(image, kernel_size=7, k_sigma=5.0, min_area=6,
                          min_elongation=3.0, max_extent=0.3, max_blob_area=60, dilate=1):
    """Tao mask khuyet diem (255 = can va).

    1. Black-hat  B = close(I) - I   lam noi vet toi mong (vet xuoc, nep gay).
       Top-hat    T = I - open(I)    lam noi vet sang (bui, tróc nhu tuong).
    2. Nguong thich nghi robust: R > median(R) + k * MAD(R), MAD chuan hoa
       x1.4826 va kep duoi o 2.0; mac dinh k = 5 (k = 4 bao nham nhieu tren anh that).
    3. Loc thanh phan lien thong: giu vet dai, manh (do thuon dai >= min_elongation)
       (do thuon dai >= min_elongation hoac do dac extent <= max_extent)
       hoac dom nho (dien tich <= max_blob_area); bo cac vung lon tu nhien
       (toc, long may, co ao) vi chung khong phai khuyet diem.
    4. Gian no (dilation) de mask phu kin bien vet hong.
    """
    gray = to_gray(image)
    size = max(3, int(kernel_size) | 1)
    blackhat = dip.black_hat(gray, size).astype(np.float64)
    tophat = dip.top_hat(gray, size).astype(np.float64)

    def _threshold(response):
        median = np.median(response)
        mad = np.median(np.abs(response - median)) * 1.4826 + 1e-6
        return response > median + float(k_sigma) * max(mad, 2.0)

    candidate = _threshold(blackhat) | _threshold(tophat)
    labels, sizes = label_components(candidate)
    count = len(sizes) - 1
    elong, extent = _shape_features(labels, count)
    keep = (sizes >= min_area) & (
        (elong >= min_elongation) | (extent <= max_extent) | (sizes <= max_blob_area)
    )
    keep[0] = False
    mask = keep[labels]
    mask = np.where(mask, 255, 0).astype(np.uint8)
    if dilate > 0:
        mask = dip.dilation(mask, kernel_size=3, iterations=int(dilate))
    return mask


