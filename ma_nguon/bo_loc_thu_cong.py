"""Bo loc tu cai dat bang NumPy: chuyen xam, loc song phuong (bilateral),
lam net unsharp mask.

Khong goi ham xu ly anh cua OpenCV. Quy uoc anh mau theo thu tu BGR
(giong OpenCV) de dung chung voi cac module khac trong du an.
"""

import numpy as np

from ma_nguon import dip

# He so ITU-R BT.601: Y = 0.299 R + 0.587 G + 0.114 B
_BT601 = np.array([0.114, 0.587, 0.299], dtype=np.float64)  # thu tu B, G, R


def _kep_uint8(mang):
    return np.clip(np.rint(mang), 0, 255).astype(np.uint8)


def sang_xam(anh):
    """Chuyen anh BGR sang anh xam theo BT.601. Anh xam tra ve nguyen ban."""
    mang = np.asarray(anh)
    if mang.ndim == 2:
        return mang.copy()
    cac_gia_tri = mang[:, :, :3].astype(np.float64) @ _BT601
    if mang.dtype == np.uint8:
        return _kep_uint8(cac_gia_tri)
    return cac_gia_tri.astype(mang.dtype)


def loc_song_phuong(anh, duong_kinh=7, khong_gian_sigma=3.0, mau_sigma=25.0):
    """Loc song phuong (Tomasi & Manduchi, 1998).

    I'(p) = (1/W_p) * sum_q G_s(||p-q||) * G_r(|I(p)-I(q)|) * I(q)
    G_s(d) = exp(-d^2 / (2 sigma_s^2)), G_r(d) = exp(-d^2 / (2 sigma_r^2)).

    Cai dat vector hoa: duyet tung do lech (dy, dx) trong cua so, cong don
    tu so va mau so tren toan anh, nen chi phi O(d^2 * N) phep toan mang.
    Voi anh mau, khoang cach cuong do lay theo chuan Euclid tren 3 kenh.
    """
    mang = np.asarray(anh)
    if mang.ndim not in (2, 3):
        raise ValueError("Anh phai la 2D hoac 3D")
    ban_kinh = max(1, int(duong_kinh) // 2)
    nguon = mang.astype(np.float64)
    don = nguon.ndim == 2
    if don:
        nguon = nguon[:, :, None]

    chieu_cao, chieu_rong = nguon.shape[:2]
    da_dem = np.pad(nguon, ((ban_kinh, ban_kinh), (ban_kinh, ban_kinh), (0, 0)), mode="reflect")
    tu_so = np.zeros_like(nguon)
    mau_so = np.zeros((chieu_cao, chieu_rong, 1), dtype=np.float64)
    khong_gian_nghich_dao = 1.0 / (2.0 * float(khong_gian_sigma) ** 2)
    mau_nghich_dao = 1.0 / (2.0 * float(mau_sigma) ** 2)

    for dy in range(-ban_kinh, ban_kinh + 1):
        for dx in range(-ban_kinh, ban_kinh + 1):
            khoang_cach2 = dy * dy + dx * dx
            if khoang_cach2 > ban_kinh * ban_kinh:
                continue  # cua so tron giong OpenCV
            da_dich = da_dem[ban_kinh + dy:ban_kinh + dy + chieu_cao, ban_kinh + dx:ban_kinh + dx + chieu_rong, :]
            chenh_lech2 = np.sum((da_dich - nguon) ** 2, axis=2, keepdims=True)
            trong_so = np.exp(-khoang_cach2 * khong_gian_nghich_dao - chenh_lech2 * mau_nghich_dao)
            tu_so += trong_so * da_dich
            mau_so += trong_so

    ra = tu_so / mau_so
    if don:
        ra = ra[:, :, 0]
    return _kep_uint8(ra) if mang.dtype == np.uint8 else ra.astype(mang.dtype)


def mat_na_unsharp(anh, luong=0.5, sigma=1.5, nguong=0.0):
    """Lam net: I_s = I + amount * (I - G_sigma * I), chi ap dung o pixel
    co |I - G*I| > threshold (tranh khuech dai nhieu o vung phang)."""
    mang = np.asarray(anh)
    kich_thuoc = int(2 * round(3 * float(sigma)) + 1)
    da_lam_mo = dip.lam_mo_gauss_thuc(mang.astype(np.float64), kich_thuoc=kich_thuoc, sigma=float(sigma))
    chi_tiet = mang.astype(np.float64) - da_lam_mo
    da_lam_net = mang.astype(np.float64) + float(luong) * chi_tiet
    if nguong > 0:
        bien_do = np.abs(chi_tiet)
        if bien_do.ndim == 3:
            bien_do = bien_do.max(axis=2, keepdims=True)
        da_lam_net = np.where(bien_do > float(nguong), da_lam_net, mang.astype(np.float64))
    return _kep_uint8(da_lam_net) if mang.dtype == np.uint8 else da_lam_net


def hieu_chinh_gamma(anh, gamma=1.0):
    """Hieu chinh gamma bang bang tra (LUT) tu tao: O = 255 * (I/255)^(1/gamma)."""
    if gamma <= 0:
        raise ValueError("Gamma phai > 0")
    bang = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** (1.0 / gamma)), 0, 255).astype(np.uint8)
    return bang[np.asarray(anh, dtype=np.uint8)]
