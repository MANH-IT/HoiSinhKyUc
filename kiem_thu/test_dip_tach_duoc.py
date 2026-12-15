"""tich_chap_tach_duoc va cac bo loc dung no phai trung cach tich chap 2D cu (_thuc_loc)."""

import numpy as np
import pytest

from ma_nguon import dip

DUNG_SAI = 1e-9


def _anh(hinh_dang, hat_giong=0, kieu_du_lieu=np.float64):
    cac_gia_tri = np.random.default_rng(hat_giong).uniform(0, 255, size=hinh_dang)
    return cac_gia_tri.astype(kieu_du_lieu) if kieu_du_lieu == np.uint8 else cac_gia_tri


CAC_HINH_DANG = [(31, 47), (31, 47, 3), (17, 9), (16, 23, 3), (5, 7)]


@pytest.mark.parametrize("hinh_dang", CAC_HINH_DANG)
@pytest.mark.parametrize("kich_thuoc,sigma", [(3, 0.8), (5, 1.0), (7, 1.0), (9, 1.5), (15, 4.0)])
def test_gauss_lam_mo_thuc_khop_2d(hinh_dang, kich_thuoc, sigma):
    anh = _anh(hinh_dang, hat_giong=kich_thuoc)
    cu = dip.tich_chap(anh, dip.nhan_gauss(kich_thuoc, sigma))
    moi = dip.lam_mo_gauss_thuc(anh, kich_thuoc, sigma)
    assert moi.shape == anh.shape
    assert np.abs(moi - cu).max() < DUNG_SAI


@pytest.mark.parametrize("hinh_dang", CAC_HINH_DANG)
@pytest.mark.parametrize("kich_thuoc,sigma", [(3, 1.0), (5, 1.0), (9, 2.0)])
def test_gauss_loc_uint8_khop_2d(hinh_dang, kich_thuoc, sigma):
    anh = _anh(hinh_dang, hat_giong=1, kieu_du_lieu=np.uint8)
    cu = dip._chuyen_dau_ra(dip.tich_chap(anh, dip.nhan_gauss(kich_thuoc, sigma)), anh)
    assert np.array_equal(dip.loc_gauss(anh, kich_thuoc, sigma), cu)


@pytest.mark.parametrize("phan_dem", ["reflect", "edge", "constant", "symmetric", "wrap"])
@pytest.mark.parametrize("hinh_dang", [(23, 29), (23, 29, 3)])
def test_gauss_dem_che_do_khop_2d(phan_dem, hinh_dang):
    anh = _anh(hinh_dang, hat_giong=2)
    cu = dip.tich_chap(anh, dip.nhan_gauss(7, 1.3), phan_dem=phan_dem)
    assert np.abs(dip.lam_mo_gauss_thuc(anh, 7, 1.3, phan_dem=phan_dem) - cu).max() < DUNG_SAI


@pytest.mark.parametrize("kx,ky", [
    ([1.0, -2.0, 0.5], [0.25, 0.5, 0.25]),        # bat doi xung
    ([1.0, 3.0], [2.0, -1.0, 4.0, 0.5]),           # do dai chan
    ([0.2, 0.0, 0.0, 0.0, 0.8], [1.0]),            # mot truc
])
@pytest.mark.parametrize("hinh_dang", [(19, 26), (19, 26, 3)])
def test_tich_chap_tach_duoc_chung_nhan_khop_ngoai(kx, ky, hinh_dang):
    anh = _anh(hinh_dang, hat_giong=3)
    cu = dip.tich_chap(anh, np.outer(ky, kx))
    assert np.abs(dip.tich_chap_tach_duoc(anh, kx, ky) - cu).max() < DUNG_SAI


def test_tich_chap_tach_duoc_tu_choi_rong_nhan():
    with pytest.raises(ValueError):
        dip.tich_chap_tach_duoc(np.zeros((4, 4)), [], [1.0])


@pytest.mark.parametrize("hinh_dang", CAC_HINH_DANG)
@pytest.mark.parametrize("kich_thuoc", [3, 5, 7])
def test_hop_lam_mo_khop_2d(hinh_dang, kich_thuoc):
    anh = _anh(hinh_dang, hat_giong=4, kieu_du_lieu=np.uint8)
    assert np.array_equal(dip.lam_mo_hop(anh, kich_thuoc), dip.loc2d(anh, dip.nhan_hop(kich_thuoc)))


@pytest.mark.parametrize("hinh_dang", [(31, 47), (31, 47, 3), (6, 5)])
def test_sobel_khop_2d(hinh_dang):
    anh = _anh(hinh_dang, hat_giong=5, kieu_du_lieu=np.uint8)
    xam = dip._nhu_thuc(dip._nhu_xam(anh))
    gx, gy = dip.cac_gradient_sobel(anh)
    assert np.abs(gx - dip._thuc_loc(xam, dip._SOBEL_X)).max() < DUNG_SAI
    assert np.abs(gy - dip._thuc_loc(xam, dip._SOBEL_Y)).max() < DUNG_SAI


def test_gauss_nhan_la_ngoai_cua_1d():
    g = dip.nhan_gauss_1d(7, 1.0)
    assert np.isclose(g.sum(), 1.0)
    assert np.array_equal(dip.nhan_gauss(7, 1.0), np.outer(g, g))
