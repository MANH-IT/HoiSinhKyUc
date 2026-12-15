import numpy as np

from nghien_cuu.dip import _chung


def rgb_sang_xam(anh, *, thu_tu_kenh="rgb", kieu_du_lieu_dau_ra=None):
    mang = _chung.xac_thuc(anh, ten="image", cac_kenh=3)
    thu_tu = _chung.thu_tu_kenh(thu_tu_kenh)
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    if thu_tu == "bgr":
        cac_muc_do = cac_muc_do[:, :, ::-1]
    do = cac_muc_do[:, :, 0]
    xanh_la = cac_muc_do[:, :, 1]
    xanh_lam = cac_muc_do[:, :, 2]
    xam = 0.299 * do + 0.587 * xanh_la + 0.114 * xanh_lam
    return _chung.tu_cac_muc_do(xam, mang, kieu_du_lieu_dau_ra=kieu_du_lieu_dau_ra)


def bgr_sang_xam(anh, *, kieu_du_lieu_dau_ra=None):
    return rgb_sang_xam(
        anh,
        thu_tu_kenh="bgr",
        kieu_du_lieu_dau_ra=kieu_du_lieu_dau_ra,
    )


def xam_sang_rgb(anh, *, kieu_du_lieu_dau_ra=None):
    mang = _chung.xac_thuc(anh, ten="image")
    if mang.ndim != 2:
        raise ValueError("gray_to_rgb chi nhan anh grayscale 2D")
    xam = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    rgb = np.stack((xam, xam, xam), axis=2)
    return _chung.tu_cac_muc_do(rgb, mang, kieu_du_lieu_dau_ra=kieu_du_lieu_dau_ra)


def rgb_sang_hsv(anh, *, thu_tu_kenh="rgb"):
    mang = _chung.xac_thuc(anh, ten="image", cac_kenh=3)
    thu_tu = _chung.thu_tu_kenh(thu_tu_kenh)
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image") / 255.0
    if thu_tu == "bgr":
        cac_muc_do = cac_muc_do[:, :, ::-1]
    do = cac_muc_do[:, :, 0]
    xanh_la = cac_muc_do[:, :, 1]
    xanh_lam = cac_muc_do[:, :, 2]

    toi_da = np.max(cac_muc_do, axis=2)
    toi_thieu = np.min(cac_muc_do, axis=2)
    delta = toi_da - toi_thieu
    gia_tri = toi_da

    do_bao_hoa = np.zeros_like(toi_da)
    khac_khong = toi_da > 0.0
    do_bao_hoa[khac_khong] = delta[khac_khong] / toi_da[khac_khong]

    sac_thai = np.zeros_like(toi_da)
    hoat_dong = delta > 0.0
    delta_an_toan = np.where(hoat_dong, delta, 1.0)
    mat_na_do = hoat_dong & (toi_da == do)
    mat_na_xanh_la = hoat_dong & ~mat_na_do & (toi_da == xanh_la)
    mat_na_xanh_lam = hoat_dong & ~mat_na_do & ~mat_na_xanh_la

    sac_thai[mat_na_do] = (60.0 * ((xanh_la - xanh_lam) / delta_an_toan)[mat_na_do]) % 360.0
    sac_thai[mat_na_xanh_la] = 60.0 * (((xanh_lam - do) / delta_an_toan)[mat_na_xanh_la] + 2.0)
    sac_thai[mat_na_xanh_lam] = 60.0 * (((do - xanh_la) / delta_an_toan)[mat_na_xanh_lam] + 4.0)
    sac_thai %= 360.0

    return np.stack((sac_thai, do_bao_hoa, gia_tri), axis=2)
