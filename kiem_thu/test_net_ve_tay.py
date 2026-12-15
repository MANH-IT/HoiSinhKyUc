import numpy as np
import pytest

from ma_nguon.to_mau_thu_cong import ve_cac_net, cac_net_ve_tu_rgba
from ma_nguon.quy_trinh_thu_cong import CauHinhThuCong, phuc_che_thu_cong


def _rgba_voi_net(h, w):
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[10:14, 5:40] = [200, 162, 138, 255]     # net da (RGB)
    rgba[30:33, 5:40] = [45, 36, 32, 255]        # net toc
    rgba[20, 5:40] = [9, 9, 9, 60]               # vien mo (alpha thap) bi bo
    return rgba


def test_net_ve_tu_rgba_giong_kich_thuoc_chuyen_rgb_sang_bgr():
    khung_ve, mat_na = cac_net_ve_tu_rgba(_rgba_voi_net(48, 64), (48, 64))
    assert khung_ve.shape == (48, 64, 3) and khung_ve.dtype == np.uint8
    assert mat_na.dtype == bool and mat_na.sum() == 4 * 35 + 3 * 35
    assert khung_ve[11, 10].tolist() == [138, 162, 200]
    assert khung_ve[31, 10].tolist() == [32, 36, 45]
    assert not mat_na[20].any() and not khung_ve[~mat_na].any()


def test_net_ve_tu_rgba_doi_ti_le_sang_anh_kich_thuoc_gan_nhat():
    khung_ve, mat_na = cac_net_ve_tu_rgba(_rgba_voi_net(48, 64), (96, 128, 3))
    assert mat_na.shape == (96, 128)
    assert mat_na.sum() == 4 * (4 * 35 + 3 * 35)
    cac_mau = {tuple(c) for c in khung_ve[mat_na].tolist()}
    assert cac_mau == {(138, 162, 200), (32, 36, 45)}


def test_net_ve_tu_rgba_tu_choi_khong_rgba():
    with pytest.raises(ValueError):
        cac_net_ve_tu_rgba(np.zeros((4, 4, 3), np.uint8), (4, 4))


def _anh_chup():
    yy, xx = np.mgrid[0:48, 0:64]
    return np.clip(60 + 2 * xx + yy, 0, 255).astype(np.uint8)


def test_phuc_che_thu_cong_dung_ve_tay_net_ve_thay_vi_cua_cau_hinh_net():
    ve_tay = cac_net_ve_tu_rgba(_rgba_voi_net(48, 64), (48, 64))
    cau_hinh = CauHinhThuCong(phong_to=1, fft_notch=False, va_anh_tu_dong=False,
                          cac_net=[{"rgb": [0, 0, 255], "width": 4, "points": [[5, 5], [40, 5]]}])
    ra, cac_buoc, _ = phuc_che_thu_cong(_anh_chup(), cau_hinh, cac_net_ve=ve_tay)
    assert ra.shape == (48, 64, 3)
    assert np.array_equal(cac_buoc["scribble_mask"], ve_tay[1])
    assert np.array_equal(cac_buoc["scribbles"], ve_tay[0])


def test_phuc_che_thu_cong_rong_ban_ve_roi_ve_nguoc_sang_cau_hinh_net():
    rong = (np.zeros((48, 64, 3), np.uint8), np.zeros((48, 64), bool))
    cac_net = [{"rgb": [200, 120, 80], "width": 4, "points": [[5, 5], [40, 30]]}]
    _, cac_buoc, _ = phuc_che_thu_cong(_anh_chup(), CauHinhThuCong(phong_to=1, va_anh_tu_dong=False, cac_net=cac_net),
                                  cac_net_ve=rong)
    assert np.array_equal(cac_buoc["scribble_mask"], ve_cac_net((48, 64), cac_net)[1])


def test_phuc_che_thu_cong_tu_choi_sai_net_ve_kich_thuoc():
    ve_tay = cac_net_ve_tu_rgba(_rgba_voi_net(48, 64), (24, 32))
    with pytest.raises(ValueError):
        phuc_che_thu_cong(_anh_chup(), CauHinhThuCong(phong_to=1, va_anh_tu_dong=False), cac_net_ve=ve_tay)
