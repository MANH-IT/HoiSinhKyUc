"""Xu ly trong mien tan so: khu nhieu tuan hoan / luoi in bao (halftone)
bang bo loc chan dai (notch) tu dong phat hien dinh pho.

Anh chan dung liet si thuong duoc chup lai tu bao in, tren anh co luoi
diem in tuan hoan. Trong pho Fourier, luoi nay tao thanh cac dinh nhon
doi xung qua tam; triet tieu cac dinh do se xoa luoi ma giu chi tiet.
"""

import numpy as np

from ma_nguon import dip
from ma_nguon.bo_loc_thu_cong import sang_xam


def pho_log(xam):
    """Pho bien do log(1 + |F(u,v)|) da dich tam (de hien thi)."""
    pho = np.fft.fftshift(np.fft.fft2(np.asarray(xam, dtype=np.float64)))
    return np.log1p(np.abs(pho))


def phat_hien_cac_dinh_tuan_hoan(xam, ti_le_ban_kinh_toi_thieu=0.06, k_sigma=5.0, cac_dinh_toi_da=40):
    """Tim cac dinh pho do nhieu tuan hoan.

    Dinh = diem ma log-pho vuot nen cuc bo (lam tron Gauss) hon k*sigma,
    nam ngoai hinh tron tan so thap ban kinh min_radius_ratio * min(H, W)
    (de khong xoa thanh phan cau truc chinh cua anh).
    Tra ve danh sach toa do (v, u) trong pho da dich tam.
    """
    log_bien_do = pho_log(xam)
    h, w = log_bien_do.shape
    nen = dip.lam_mo_gauss_thuc(log_bien_do, kich_thuoc=15, sigma=4.0)
    phan_du = log_bien_do - nen
    yy, xx = np.mgrid[0:h, 0:w]
    ban_kinh = np.hypot(yy - h // 2, xx - w // 2)
    hop_le = ban_kinh > float(ti_le_ban_kinh_toi_thieu) * min(h, w)
    cac_gia_tri = phan_du[hop_le]
    trung_vi = np.median(cac_gia_tri)
    mad = np.median(np.abs(cac_gia_tri - trung_vi)) * 1.4826 + 1e-9
    cac_ung_vien = hop_le & (phan_du > trung_vi + float(k_sigma) * mad)
    # Chi giu cuc dai dia phuong (3x3) de moi dinh chi lay mot diem.
    toi_da_cuc_bo = dip.phep_gian_no(phan_du, kich_thuoc_nhan=3)
    cac_ung_vien &= phan_du >= toi_da_cuc_bo
    ys, xs = np.nonzero(cac_ung_vien)
    thu_tu = np.argsort(-phan_du[ys, xs])[:cac_dinh_toi_da]
    return [(int(ys[i]), int(xs[i])) for i in thu_tu]


def loc_notch(xam, cac_dinh, sigma=3.0):
    """Bo loc chan dai Gauss: H(u,v) = prod_k [1 - exp(-D_k^2 / (2 sigma^2))]
    voi D_k la khoang cach toi dinh thu k va dinh doi xung cua no."""
    h, w = np.asarray(xam).shape
    yy, xx = np.mgrid[0:h, 0:w]
    H = np.ones((h, w), dtype=np.float64)
    cy, cx = h // 2, w // 2
    for v, u in cac_dinh:
        for py, px in ((v, u), (2 * cy - v, 2 * cx - u)):
            d2 = (yy - py) ** 2 + (xx - px) ** 2
            H *= 1.0 - np.exp(-d2 / (2.0 * sigma ** 2))
    return H


def loai_bo_nhieu_tuan_hoan(anh, ti_le_ban_kinh_toi_thieu=0.06, k_sigma=5.0, sigma=3.0, cac_dinh_toi_da=40):
    """G = F^{-1}{ H . F{I} }. Tra ve (anh_da_loc, H, danh_sach_dinh)."""
    xam = sang_xam(anh).astype(np.float64)
    cac_dinh = phat_hien_cac_dinh_tuan_hoan(xam, ti_le_ban_kinh_toi_thieu, k_sigma, cac_dinh_toi_da)
    if not cac_dinh:
        return sang_xam(anh).copy(), np.ones_like(xam), cac_dinh
    H = loc_notch(xam, cac_dinh, sigma)
    pho = np.fft.fftshift(np.fft.fft2(xam))
    da_loc = np.real(np.fft.ifft2(np.fft.ifftshift(pho * H)))
    return np.clip(np.rint(da_loc), 0, 255).astype(np.uint8), H, cac_dinh
