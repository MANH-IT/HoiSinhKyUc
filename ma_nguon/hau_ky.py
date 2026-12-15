import cv2
import numpy as np

from ma_nguon.tien_xu_ly import mat_na_unsharp


def _chia_bgr(anh):
    if anh.ndim == 2:
        return cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR), True
    if anh.ndim == 3 and anh.shape[2] == 4:
        return cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR), False
    return anh, False


def _phuc_che_do_sau(bgr_ket_qua, xam_da):
    if xam_da:
        return cv2.cvtColor(bgr_ket_qua, cv2.COLOR_BGR2GRAY)
    return bgr_ket_qua


def sac_do_muot(anh, cuong_do=0.5, duong_kinh=7):
    if cuong_do <= 0:
        return anh.copy()

    bgr, xam_da = _chia_bgr(np.asarray(anh))
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    cuong_do = float(np.clip(cuong_do, 0.0, 1.0))
    duong_kinh = max(3, int(duong_kinh) | 1)
    sigma = 15.0 + 60.0 * cuong_do

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    do_sang, kenh_a, kenh_b = cv2.split(lab)

    muot_a = cv2.bilateralFilter(kenh_a, duong_kinh, sigma, sigma)
    muot_b = cv2.bilateralFilter(kenh_b, duong_kinh, sigma, sigma)

    kenh_a = cv2.addWeighted(
        kenh_a, 1.0 - cuong_do, muot_a, cuong_do, 0
    )
    kenh_b = cv2.addWeighted(
        kenh_b, 1.0 - cuong_do, muot_b, cuong_do, 0
    )

    da_gop = cv2.merge((do_sang, kenh_a, kenh_b))
    ket_qua = cv2.cvtColor(da_gop, cv2.COLOR_LAB2BGR)
    return _phuc_che_do_sau(ket_qua, xam_da)


def can_bang_trang_tu_dong(anh, cuong_do=0.3, thap=0.5, cao=99.5):
    if cuong_do <= 0:
        return anh.copy()

    bgr, xam_da = _chia_bgr(np.asarray(anh))
    if xam_da:
        return anh.copy()

    cuong_do = float(np.clip(cuong_do, 0.0, 1.0))
    nguon = bgr.astype(np.float32)
    can_bang = nguon.copy()

    for kenh in range(3):
        cac_gia_tri = nguon[:, :, kenh]
        gia_tri_thap = float(np.percentile(cac_gia_tri, thap))
        gia_tri_cao = float(np.percentile(cac_gia_tri, cao))
        khoang = gia_tri_cao - gia_tri_thap
        if khoang < 1e-3:
            continue
        keo_gian = np.clip(
            (cac_gia_tri - gia_tri_thap) * (255.0 / khoang),
            0.0,
            255.0,
        )
        can_bang[:, :, kenh] = (
            cac_gia_tri * (1.0 - cuong_do) + keo_gian * cuong_do
        )

    ket_qua = np.clip(can_bang, 0, 255).astype(np.uint8)
    return _phuc_che_do_sau(ket_qua, xam_da)


def ket_thuc(
    anh,
    lam_net=0.2,
    ban_kinh_lam_net=1.5,
    nguong_lam_net=4.0,
    muot_sac_do=0.0,
    can_bang_trang=0.0,
):
    ket_qua = np.asarray(anh)
    if can_bang_trang > 0:
        ket_qua = can_bang_trang_tu_dong(ket_qua, cuong_do=can_bang_trang)
    if muot_sac_do > 0:
        ket_qua = sac_do_muot(ket_qua, cuong_do=muot_sac_do)
    return mat_na_unsharp(
        ket_qua,
        luong=lam_net,
        ban_kinh=ban_kinh_lam_net,
        nguong=nguong_lam_net,
    )
