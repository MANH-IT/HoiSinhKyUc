import numpy as np

from nghien_cuu.dip import _chung


def dung_gamma(anh, gamma=1.0, *, kieu_du_lieu_dau_ra=None):
    mang = _chung.xac_thuc(anh, ten="image")
    gamma = _chung.thuc_duong(gamma, ten="gamma")
    da_chuan_hoa = _chung.sang_cac_muc_do_thuc(mang, ten="image") / 255.0
    da_hieu_chinh = np.power(da_chuan_hoa, gamma) * 255.0
    return _chung.tu_cac_muc_do(da_hieu_chinh, mang, kieu_du_lieu_dau_ra=kieu_du_lieu_dau_ra)
