"""Phat hien khuyet diem tu cai dat (bo loc hinh dang theo do thuon dai va do dac).

- phat_hien_cac_khuyet_diem_thu_cong: phat hien vet xuoc/vet bui bang hinh thai hoc
  (black-hat / top-hat tu ma_nguon.dip), nguong thich nghi va loc thanh phan
  lien thong tu cai dat.
- va_anh_fmm: thuat toan Telea (2004) "An Image Inpainting Technique Based
  on the Fast Marching Method", J. Graphics Tools 9(1).
- va_anh_khuech_tan: va bang khuech tan dieu hoa (giai phuong trinh Laplace
  lap Jacobi), dung lam moc so sanh.

Chi dung NumPy va heapq; khong goi cv2.inpaint.
"""

from collections import deque

import numpy as np

from ma_nguon import dip
from ma_nguon.bo_loc_thu_cong import sang_xam



# ---------------------------------------------------------------------------
# Phat hien khuyet diem
# ---------------------------------------------------------------------------
def cac_thanh_phan_nhan_ten(mat_na, lien_thong=8):
    """Gan nhan thanh phan lien thong bang BFS. Tra ve (labels, sizes)."""
    nhi_phan = np.asarray(mat_na) > 0
    chieu_cao, chieu_rong = nhi_phan.shape
    cac_nhan_ten = np.zeros((chieu_cao, chieu_rong), dtype=np.int32)
    if lien_thong == 8:
        so_buoc = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        so_buoc = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    cac_kich_thuoc = [0]
    hien_tai = 0
    for y0, x0 in zip(*np.nonzero(nhi_phan)):
        if cac_nhan_ten[y0, x0]:
            continue
        hien_tai += 1
        cac_nhan_ten[y0, x0] = hien_tai
        hang_doi = deque([(y0, x0)])
        so_luong = 0
        while hang_doi:
            y, x = hang_doi.popleft()
            so_luong += 1
            for dy, dx in so_buoc:
                ny, nx = y + dy, x + dx
                if 0 <= ny < chieu_cao and 0 <= nx < chieu_rong and nhi_phan[ny, nx] and not cac_nhan_ten[ny, nx]:
                    cac_nhan_ten[ny, nx] = hien_tai
                    hang_doi.append((ny, nx))
        cac_kich_thuoc.append(so_luong)
    return cac_nhan_ten, np.array(cac_kich_thuoc, dtype=np.int64)


def _dac_trung_hinh_dang(cac_nhan_ten, so_luong):
    """Dac trung hinh dang cho tung thanh phan lien thong:
    - elongation = canh dai / canh ngan cua hop bao
    - extent     = dien tich / dien tich hop bao (vet xuoc cheo, giao nhau -> nho)"""
    do_thuon = np.zeros(so_luong + 1)
    do_dac = np.ones(so_luong + 1)
    ys, xs = np.nonzero(cac_nhan_ten)
    lab = cac_nhan_ten[ys, xs]
    thu_tu = np.argsort(lab, kind="stable")
    lab, ys, xs = lab[thu_tu], ys[thu_tu], xs[thu_tu]
    gioi_han = np.searchsorted(lab, np.arange(1, so_luong + 2))
    for k in range(1, so_luong + 1):
        a, b = gioi_han[k - 1], gioi_han[k]
        if a == b:
            continue
        h = ys[a:b].max() - ys[a:b].min() + 1
        w = xs[a:b].max() - xs[a:b].min() + 1
        do_thuon[k] = max(h, w) / max(1, min(h, w))
        do_dac[k] = (b - a) / float(h * w)
    return do_thuon, do_dac


def phat_hien_cac_khuyet_diem_thu_cong(anh, kich_thuoc_nhan=7, k_sigma=5.0, dien_tich_toi_thieu=6,
                          do_thuon_dai_toi_thieu=3.0, do_dac_toi_da=0.3, dien_tich_dom_toi_da=60, gian_no=1):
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
    xam = sang_xam(anh)
    kich_thuoc = max(3, int(kich_thuoc_nhan) | 1)
    mu_den = dip.mu_den(xam, kich_thuoc).astype(np.float64)
    mu_trang = dip.mu_tren(xam, kich_thuoc).astype(np.float64)

    def _nguong(dap_ung):
        trung_vi = np.median(dap_ung)
        mad = np.median(np.abs(dap_ung - trung_vi)) * 1.4826 + 1e-6
        return dap_ung > trung_vi + float(k_sigma) * max(mad, 2.0)

    ung_vien = _nguong(mu_den) | _nguong(mu_trang)
    cac_nhan_ten, cac_kich_thuoc = cac_thanh_phan_nhan_ten(ung_vien)
    so_luong = len(cac_kich_thuoc) - 1
    do_thuon, do_dac = _dac_trung_hinh_dang(cac_nhan_ten, so_luong)
    giu = (cac_kich_thuoc >= dien_tich_toi_thieu) & (
        (do_thuon >= do_thuon_dai_toi_thieu) | (do_dac <= do_dac_toi_da) | (cac_kich_thuoc <= dien_tich_dom_toi_da)
    )
    giu[0] = False
    mat_na = giu[cac_nhan_ten]
    mat_na = np.where(mat_na, 255, 0).astype(np.uint8)
    if gian_no > 0:
        mat_na = dip.phep_gian_no(mat_na, kich_thuoc_nhan=3, so_vong=int(gian_no))
    return mat_na


