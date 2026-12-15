import numpy as np

from nghien_cuu.dip import _chung
from nghien_cuu.dip.bo_loc import cac_muc_do_lam_mo, nhan_gauss


def uoc_luong_mad_nhieu(anh, *, sigma=1.0, ban_kinh=None, phan_dem="reflect"):
    mang = _chung.xac_thuc(anh, ten="image")
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    nhan = nhan_gauss(sigma=sigma, ban_kinh=ban_kinh)
    da_lam_mo = cac_muc_do_lam_mo(
        cac_muc_do,
        sigma=sigma,
        ban_kinh=ban_kinh,
        phan_dem=phan_dem,
    )
    phan_du = cac_muc_do - da_lam_mo
    can_giua = np.abs(phan_du - np.median(phan_du))
    mad = float(np.median(can_giua)) * 1.4826

    nua = (nhan.shape[0] - 1) // 2
    trong_so_tam = float(nhan[nua, nua])
    nang_luong = float(np.sum(nhan ** 2))
    he_so_phuong_sai = max(1.0 - 2.0 * trong_so_tam + nang_luong, 1e-12)
    uoc_luong = mad / np.sqrt(he_so_phuong_sai)

    return float(uoc_luong if mang.dtype == np.uint8 else uoc_luong / 255.0)


def uoc_luong_nhieu(anh, *, sigma=1.0, ban_kinh=None, phan_dem="reflect"):
    return uoc_luong_mad_nhieu(
        anh,
        sigma=sigma,
        ban_kinh=ban_kinh,
        phan_dem=phan_dem,
    )
