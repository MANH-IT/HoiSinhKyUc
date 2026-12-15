"""So khop ban ma tran thua (csr) cua superres_manual voi cach tinh dang ma tran day cu."""

import numpy as np
import pytest
from scipy import sparse

from ma_nguon import dip
from ma_nguon.sieu_phan_giai_thu_cong import _nhan_khoa, _ma_tran_lay_mau_lai, doi_kich_thuoc_bicubic, lam_suy_giam, phong_to_ibp

DUNG_SAI = 1e-6


# ---- Ban tham chieu: code ma tran day truoc khi chuyen sang csr ----
def _ma_tran_lay_mau_lai_day(n_vao, n_ra, a=-0.75):
    ti_le = n_vao / n_ra
    cac_tam = (np.arange(n_ra) + 0.5) * ti_le - 0.5
    co_so = np.floor(cac_tam).astype(int)
    M = np.zeros((n_ra, n_vao))
    for k in range(-1, 3):
        chi_so = co_so + k
        trong_so = _nhan_khoa(cac_tam - chi_so, a)
        np.add.at(M, (np.arange(n_ra), np.clip(chi_so, 0, n_vao - 1)), trong_so)
    return M


def _bicubic_day(nguon, h_ra, w_ra, a=-0.75):
    My = _ma_tran_lay_mau_lai_day(nguon.shape[0], h_ra, a)
    Mx = _ma_tran_lay_mau_lai_day(nguon.shape[1], w_ra, a)
    if nguon.ndim == 2:
        return My @ nguon @ Mx.T
    return np.einsum("ij,jkc,lk->ilc", My, nguon, Mx)


def _lam_suy_giam_day(nguon, ti_le=2, sigma=1.0):
    kich_thuoc = int(2 * round(3 * sigma) + 1)
    da_lam_mo = dip.lam_mo_gauss_thuc(nguon, kich_thuoc=kich_thuoc, sigma=sigma) if sigma > 0 else nguon
    h, w = (nguon.shape[0] // ti_le) * ti_le, (nguon.shape[1] // ti_le) * ti_le
    da_lam_mo = da_lam_mo[:h, :w]
    if nguon.ndim == 2:
        return da_lam_mo.reshape(h // ti_le, ti_le, w // ti_le, ti_le).mean(axis=(1, 3))
    return da_lam_mo.reshape(h // ti_le, ti_le, w // ti_le, ti_le, -1).mean(axis=(1, 3))


def _ibp_day(Y, ti_le=2, so_vong=10, buoc_nhay=1.0, sigma=1.0):
    h_ra, w_ra = Y.shape[0] * ti_le, Y.shape[1] * ti_le
    X = _bicubic_day(Y, h_ra, w_ra)
    for _ in range(so_vong):
        X = X + buoc_nhay * _bicubic_day(Y - _lam_suy_giam_day(X, ti_le, sigma), h_ra, w_ra)
    return X


def _anh(hinh_dang, hat_giong=0):
    return np.random.default_rng(hat_giong).uniform(0, 255, size=hinh_dang)


@pytest.mark.parametrize("n_vao,n_ra", [(7, 14), (37, 74), (40, 17), (64, 32), (5, 5), (1, 3)])
def test_lay_mau_lai_ma_tran_la_csr_va_khop_day(n_vao, n_ra):
    M = _ma_tran_lay_mau_lai(n_vao, n_ra)
    assert sparse.isspmatrix_csr(M)
    assert M.shape == (n_ra, n_vao)
    assert np.diff(M.indptr).max() <= 4
    assert np.abs(M.toarray() - _ma_tran_lay_mau_lai_day(n_vao, n_ra)).max() < DUNG_SAI


@pytest.mark.parametrize("hinh_dang,ra", [((23, 31), (46, 62)), ((23, 31, 3), (46, 62)),
                                       ((40, 36), (17, 25)), ((40, 36, 3), (17, 25))])
def test_bicubic_doi_kich_thuoc_phong_len_va_xuong_khop_day(hinh_dang, ra):
    nguon = _anh(hinh_dang)
    assert np.abs(doi_kich_thuoc_bicubic(nguon, *ra) - _bicubic_day(nguon, *ra)).max() < DUNG_SAI


@pytest.mark.parametrize("hinh_dang", [(24, 30), (25, 31), (24, 30, 3)])
def test_lam_suy_giam_khop_day(hinh_dang):
    nguon = _anh(hinh_dang, hat_giong=1)
    assert np.abs(lam_suy_giam(nguon, 2, 1.0) - _lam_suy_giam_day(nguon, 2, 1.0)).max() < DUNG_SAI


def test_ibp_phong_to_khop_day_thuc():
    Y = _anh((21, 27), hat_giong=2)
    assert np.abs(phong_to_ibp(Y, 2, 5) - _ibp_day(Y, 2, 5)).max() < DUNG_SAI


def test_ibp_phong_to_uint8_khop_day():
    Y = _anh((21, 27), hat_giong=3).astype(np.uint8)
    day = np.clip(np.rint(_ibp_day(Y.astype(np.float64), 2, 5)), 0, 255).astype(np.uint8)
    assert np.array_equal(phong_to_ibp(Y, 2, 5), day)
