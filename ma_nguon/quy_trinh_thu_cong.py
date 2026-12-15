"""Pipeline phuc che "khong AI" (--no-ai): moi buoc deu dung thuat toan
tu cai dat trong du an.

  1. Chuyen xam BT.601                         (bo_loc_thu_cong.sang_xam)
  2. Khu luoi in tuan hoan bang FFT notch      (frequency.remove_periodic_noise)
  3. Khu nhieu bao toan bien: loc song phuong  (bo_loc_thu_cong.loc_song_phuong)
  4. Phat hien vet xuoc/bui + va FMM Telea     (inpaint_manual)
  5. Tang tuong phan CLAHE + gamma             (dip.clahe, bo_loc_thu_cong.hieu_chinh_gamma)
  6. To mau co huong dan Levin 2004            (to_mau_thu_cong.to_mau_levin)
  7. Phong to IBP + lam net unsharp            (superres_manual, filters_manual)
"""

import time
from dataclasses import dataclass, field

import numpy as np

from ma_nguon import dip
from ma_nguon.to_mau_thu_cong import to_mau_levin, ve_cac_net
from ma_nguon.bo_loc_thu_cong import loc_song_phuong, hieu_chinh_gamma, sang_xam, mat_na_unsharp
from ma_nguon.tan_so import loai_bo_nhieu_tuan_hoan
from ma_nguon.cac_khuyet_diem_thu_cong import phat_hien_cac_khuyet_diem_thu_cong
from ma_nguon.va_anh_thu_cong import va_anh_fmm
from ma_nguon.sieu_phan_giai_thu_cong import phong_to_ibp


@dataclass
class CauHinhThuCong:
    fft_notch: bool = True
    fft_k_sigma: float = 5.0
    duong_kinh_song_phuong: int = 9
    khong_gian_sigma_song_phuong: float = 4.0
    mau_sigma_song_phuong: float = 30.0
    va_anh_tu_dong: bool = True
    nhan_khuyet_diem: int = 7
    sigma_k_khuyet_diem: float = 5.0
    ban_kinh_va_anh: int = 3
    kep_clahe: float = 1.5
    luoi_clahe: tuple = (8, 8)
    gamma: float = 1.05
    cac_net: list = field(default_factory=list)
    phong_to: int = 2
    so_vong_ibp: int = 10
    luong_lam_net: float = 0.4
    sigma_lam_net: float = 1.2
    nguong_lam_net: float = 3.0


def _cac_kenh(anh, ham):
    if anh.ndim == 2:
        return ham(anh)
    return np.stack([ham(anh[:, :, c]) for c in range(anh.shape[2])], axis=2)


def phuc_che_thu_cong(anh, cau_hinh=None, mat_na_va_anh=None, cac_net_ve=None):
    """Chay pipeline va tra ve (anh_ket_qua, dict cac buoc trung gian, dict thoi gian ms).

    scribbles: tuy chon (scribble_bgr, scribble_mask) cung kich thuoc anh, vd. net
    ve tay tren giao dien (to_mau_thu_cong.cac_net_ve_tu_rgba); neu co thi dung
    thay cho config.strokes.
    """
    cau_hinh = cau_hinh or CauHinhThuCong()
    cac_buoc, thoi_gian = {}, {}

    def _buoc_nhay(ten, ham):
        bat_dau = time.perf_counter()
        gia_tri = ham()
        thoi_gian[ten] = (time.perf_counter() - bat_dau) * 1000.0
        cac_buoc[ten] = gia_tri
        return gia_tri

    xam = _buoc_nhay("gray", lambda: sang_xam(anh))
    hien_tai = xam
    thong_tin = {"fft_peaks": 0, "defect_ratio": 0.0}

    if cau_hinh.fft_notch:
        def _fft():
            ra, _, cac_dinh = loai_bo_nhieu_tuan_hoan(hien_tai, k_sigma=cau_hinh.fft_k_sigma)
            thong_tin["fft_peaks"] = len(cac_dinh)
            return ra
        hien_tai = _buoc_nhay("fft", _fft)

    hien_tai = _buoc_nhay("denoise", lambda: loc_song_phuong(
        hien_tai, cau_hinh.duong_kinh_song_phuong, cau_hinh.khong_gian_sigma_song_phuong, cau_hinh.mau_sigma_song_phuong))

    if mat_na_va_anh is not None or cau_hinh.va_anh_tu_dong:
        mat_na = mat_na_va_anh if mat_na_va_anh is not None else phat_hien_cac_khuyet_diem_thu_cong(
            hien_tai, kich_thuoc_nhan=cau_hinh.nhan_khuyet_diem, k_sigma=cau_hinh.sigma_k_khuyet_diem)
        cac_buoc["defect_mask"] = mat_na
        thong_tin["defect_ratio"] = float(np.count_nonzero(mat_na) / mat_na.size)
        hien_tai = _buoc_nhay("inpaint", lambda: va_anh_fmm(hien_tai, mat_na, cau_hinh.ban_kinh_va_anh))

    hien_tai = _buoc_nhay("enhance", lambda: hieu_chinh_gamma(
        dip.clahe(hien_tai, kep_gioi_han=cau_hinh.kep_clahe, luoi_o_luoi=cau_hinh.luoi_clahe), cau_hinh.gamma))

    if cac_net_ve is not None and not np.any(cac_net_ve[1]):
        cac_net_ve = None
    if cac_net_ve is not None or cau_hinh.cac_net:
        def _mau():
            if cac_net_ve is not None:
                khung_ve, mat_na_net = cac_net_ve
                if mat_na_net.shape != hien_tai.shape[:2]:
                    raise ValueError("scribbles phai cung kich thuoc anh dau vao")
            else:
                khung_ve, mat_na_net = ve_cac_net(hien_tai.shape, cau_hinh.cac_net)
            cac_buoc["scribbles"] = khung_ve
            cac_buoc["scribble_mask"] = mat_na_net
            return to_mau_levin(hien_tai, khung_ve, mat_na_net)
        hien_tai = _buoc_nhay("colorize", _mau)

    if cau_hinh.phong_to > 1:
        hien_tai = _buoc_nhay("upscale", lambda: _cac_kenh(
            hien_tai, lambda kenh: phong_to_ibp(kenh, cau_hinh.phong_to, cau_hinh.so_vong_ibp)))

    hien_tai = _buoc_nhay("sharpen", lambda: mat_na_unsharp(
        hien_tai, cau_hinh.luong_lam_net, cau_hinh.sigma_lam_net, cau_hinh.nguong_lam_net))
    cac_buoc["info"] = thong_tin
    return hien_tai, cac_buoc, thoi_gian
