"""Chi so danh gia chat luong anh tu cai dat.

PSNR, SSIM (Wang et al., 2004), MSE/MAE va entropy Shannon duoc tinh bang
NumPy, khong phu thuoc scikit-image. Cac chi so khong can tham chieu
(BRISQUE/NIQE) chi kha dung khi moi truong co OpenCV contrib; neu thieu,
ham tra ve None thay vi loi.
"""

import cv2
import numpy as np

from ma_nguon.dip import lam_mo_gauss_thuc


def _nhu_xam(anh):
    mang = np.asarray(anh)
    if mang.ndim == 2:
        return mang
    if mang.ndim == 3 and mang.shape[2] == 4:
        mang = cv2.cvtColor(mang, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(mang, cv2.COLOR_BGR2GRAY)


def _nhu_thuc_xam(anh):
    return _nhu_xam(anh).astype(np.float64)


def _nhu_uint8_xam(anh):
    mang = np.asarray(anh)
    if mang.dtype != np.uint8:
        mang = np.clip(np.rint(mang), 0, 255).astype(np.uint8)
    return _nhu_xam(mang)


def _xac_thuc_cap(tham_chieu, anh):
    tham_chieu = np.asarray(tham_chieu)
    anh = np.asarray(anh)
    if tham_chieu.shape != anh.shape:
        raise ValueError(
            "Anh tham chieu va anh can danh gia phai cung kich thuoc"
        )
    return tham_chieu, anh


def mse(tham_chieu, anh):
    tham_chieu, anh = _xac_thuc_cap(tham_chieu, anh)
    chenh_lech = tham_chieu.astype(np.float64) - anh.astype(np.float64)
    return float(np.mean(chenh_lech ** 2))


def mae(tham_chieu, anh):
    tham_chieu, anh = _xac_thuc_cap(tham_chieu, anh)
    chenh_lech = tham_chieu.astype(np.float64) - anh.astype(np.float64)
    return float(np.mean(np.abs(chenh_lech)))


def psnr(tham_chieu, anh, khoang_du_lieu=255.0):
    loi = mse(tham_chieu, anh)
    if loi == 0.0:
        return float("inf")
    return float(10.0 * np.log10((khoang_du_lieu ** 2) / loi))


def ssim(
    tham_chieu,
    anh,
    khoang_du_lieu=255.0,
    kich_thuoc_cua_so=11,
    sigma=1.5,
    day_du=False,
):
    tham_chieu, anh = _xac_thuc_cap(tham_chieu, anh)
    x = _nhu_thuc_xam(tham_chieu)
    y = _nhu_thuc_xam(anh)

    c1 = (0.01 * khoang_du_lieu) ** 2
    c2 = (0.03 * khoang_du_lieu) ** 2

    mu_x = lam_mo_gauss_thuc(x, kich_thuoc_cua_so, sigma)
    mu_y = lam_mo_gauss_thuc(y, kich_thuoc_cua_so, sigma)
    binh_phuong_x_mu = mu_x ** 2
    binh_phuong_y_mu = mu_y ** 2
    mu_xy = mu_x * mu_y

    binh_phuong_x_sigma = lam_mo_gauss_thuc(x * x, kich_thuoc_cua_so, sigma) - binh_phuong_x_mu
    binh_phuong_y_sigma = lam_mo_gauss_thuc(y * y, kich_thuoc_cua_so, sigma) - binh_phuong_y_mu
    sigma_xy = lam_mo_gauss_thuc(x * y, kich_thuoc_cua_so, sigma) - mu_xy

    binh_phuong_x_sigma = np.maximum(binh_phuong_x_sigma, 0.0)
    binh_phuong_y_sigma = np.maximum(binh_phuong_y_sigma, 0.0)

    tu_so = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    mau_so = (binh_phuong_x_mu + binh_phuong_y_mu + c1) * (binh_phuong_x_sigma + binh_phuong_y_sigma + c2)
    ban_do_ssim = tu_so / mau_so
    diem_so = float(np.mean(ban_do_ssim))
    if day_du:
        return diem_so, ban_do_ssim
    return diem_so


def entropy(anh, da_chuan_hoa=False):
    xam = _nhu_uint8_xam(anh)
    cac_so_luong = np.bincount(xam.ravel(), minlength=256).astype(np.float64)
    cac_xac_suat = cac_so_luong[cac_so_luong > 0] / cac_so_luong.sum()
    gia_tri = float(-np.sum(cac_xac_suat * np.log2(cac_xac_suat)))
    if da_chuan_hoa:
        return gia_tri / 8.0
    return gia_tri


def danh_gia(tham_chieu, anh, khoang_du_lieu=255.0):
    return {
        "psnr": psnr(tham_chieu, anh, khoang_du_lieu=khoang_du_lieu),
        "ssim": ssim(tham_chieu, anh, khoang_du_lieu=khoang_du_lieu),
        "mse": mse(tham_chieu, anh),
        "mae": mae(tham_chieu, anh),
        "entropy": entropy(anh),
    }


def _nha_may_chat_luong(ten):
    chat_luong = getattr(cv2, "quality", None)
    if chat_luong is None:
        return None
    nha_may = getattr(chat_luong, ten, None)
    return nha_may if nha_may is not None else None


def brisque(anh):
    nha_may = _nha_may_chat_luong("QualityBRISQUE_create")
    if nha_may is None:
        return None
    try:
        bo_cham_diem = nha_may()
        diem_so = bo_cham_diem.compute(cv2.cvtColor(_nhu_uint8_xam(anh), cv2.COLOR_GRAY2BGR))
        return float(diem_so[0])
    except Exception:
        return None


def niqe(anh):
    nha_may = _nha_may_chat_luong("QualityNIQE_create")
    if nha_may is None:
        return None
    try:
        bo_cham_diem = nha_may()
        diem_so = bo_cham_diem.compute(cv2.cvtColor(_nhu_uint8_xam(anh), cv2.COLOR_GRAY2BGR))
        return float(diem_so[0])
    except Exception:
        return None


def cac_chi_so_do_tham_chieu_khong(anh):
    return {
        "brisque": brisque(anh),
        "niqe": niqe(anh),
    }
