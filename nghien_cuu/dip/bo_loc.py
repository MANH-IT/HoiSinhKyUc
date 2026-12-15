import numpy as np

from nghien_cuu.dip import _chung


def nhan_gauss(sigma=1.0, ban_kinh=None):
    sigma = _chung.thuc_duong(sigma, ten="sigma")
    if ban_kinh is None:
        da_tinh = max(1, int(np.ceil(3.0 * sigma)))
    else:
        da_tinh = _chung.nguyen_duong(ban_kinh, ten="radius")
    cac_do_doi = np.arange(-da_tinh, da_tinh + 1, dtype=np.float64)
    dong = np.exp(-(cac_do_doi ** 2) / (2.0 * sigma ** 2))
    dong /= dong.sum()
    return np.outer(dong, dong)


def _dem(cac_muc_do, ban_kinh, phan_dem):
    che_do = {
        "reflect": "reflect",
        "edge": "edge",
        "constant": "constant",
    }[phan_dem]
    cac_chieu_rong = ((ban_kinh, ban_kinh), (ban_kinh, ban_kinh)) + ((0, 0),) * (cac_muc_do.ndim - 2)
    return np.pad(cac_muc_do, cac_chieu_rong, mode=che_do)


def cac_muc_do_lam_mo(cac_muc_do, sigma=1.0, ban_kinh=None, phan_dem="reflect"):
    cac_muc_do = np.asarray(cac_muc_do, dtype=np.float64)
    if cac_muc_do.ndim not in (2, 3):
        raise ValueError("levels phai la mang 2D hoac 3D")
    che_do = _chung.che_do_dem(phan_dem)
    nhan = nhan_gauss(sigma=sigma, ban_kinh=ban_kinh)
    nua = (nhan.shape[0] - 1) // 2
    chieu_cao, chieu_rong = cac_muc_do.shape[:2]
    da_dem = _dem(cac_muc_do, nua, che_do)
    ket_qua = np.zeros_like(cac_muc_do, dtype=np.float64)

    for dy in range(nhan.shape[0]):
        bat_dau_y = dy
        ket_thuc_y = bat_dau_y + chieu_cao
        for dx in range(nhan.shape[1]):
            bat_dau_x = dx
            ket_thuc_x = bat_dau_x + chieu_rong
            trong_so = nhan[dy, dx]
            ket_qua += trong_so * da_dem[bat_dau_y:ket_thuc_y, bat_dau_x:ket_thuc_x]

    return ket_qua


def loc_gauss(anh, sigma=1.0, ban_kinh=None, phan_dem="reflect"):
    mang = _chung.xac_thuc(anh, ten="image")
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    da_lam_mo = cac_muc_do_lam_mo(cac_muc_do, sigma=sigma, ban_kinh=ban_kinh, phan_dem=phan_dem)
    return _chung.tu_cac_muc_do(da_lam_mo, mang)
