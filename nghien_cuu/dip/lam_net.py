import numpy as np

from nghien_cuu.dip import _chung
from nghien_cuu.dip.bo_loc import cac_muc_do_lam_mo


def mat_na_unsharp(
    anh,
    *,
    cuong_do=1.0,
    sigma=1.0,
    nguong=0.0,
    phan_dem="reflect",
):
    mang = _chung.xac_thuc(anh, ten="image")
    cuong_do = _chung.thuc_khong_am(cuong_do, ten="strength")
    sigma = _chung.thuc_duong(sigma, ten="sigma")
    nguong = _chung.thuc_khong_am(nguong, ten="threshold")
    _chung.che_do_dem(phan_dem)

    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    da_lam_mo = cac_muc_do_lam_mo(cac_muc_do, sigma=sigma, phan_dem=phan_dem)
    chi_tiet = cac_muc_do - da_lam_mo

    if nguong > 0.0:
        bien_do = (
            np.max(np.abs(chi_tiet), axis=2)
            if chi_tiet.ndim == 3
            else np.abs(chi_tiet)
        )
        mat_na_mem = cac_muc_do_lam_mo(bien_do, sigma=1.0, phan_dem=phan_dem)
        mat_na = mat_na_mem > nguong
        if chi_tiet.ndim == 3:
            mat_na = mat_na[:, :, None]
        chi_tiet = chi_tiet * mat_na

    da_lam_net = cac_muc_do + cuong_do * chi_tiet
    return _chung.tu_cac_muc_do(da_lam_net, mang)
