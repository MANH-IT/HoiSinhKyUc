import cv2
import numpy as np

from ma_nguon import dip


def _le(gia_tri):
    gia_tri = max(1, int(gia_tri))
    return gia_tri if gia_tri % 2 == 1 else gia_tri + 1


def khu_nhieu(anh, phuong_phap="median", cuong_do=3, cach_cai_dat="opencv"):
    if phuong_phap == "none":
        return anh.copy()

    if phuong_phap == "median":
        if cach_cai_dat == "manual":
            return dip.loc_trung_vi(anh, _le(cuong_do))
        return cv2.medianBlur(anh, _le(cuong_do))

    if phuong_phap == "nlm":
        h = float(max(1, cuong_do))
        if anh.ndim == 2:
            return cv2.fastNlMeansDenoising(anh, None, h, 7, 21)
        return cv2.fastNlMeansDenoisingColored(anh, None, h, h, 7, 21)

    if phuong_phap == "bilateral":
        duong_kinh = max(3, _le(int(cuong_do) * 2 + 1))
        sigma = float(max(5, int(cuong_do) * 12))
        return cv2.bilateralFilter(
            anh,
            duong_kinh,
            sigma,
            sigma,
        )

    raise ValueError(f"Bo loc khong ho tro: {phuong_phap}")


def tang_cuong_tuong_phan(
    anh,
    kep_gioi_han=2.0,
    kich_thuoc_luoi_o_luoi=(8, 8),
    cach_cai_dat="opencv",
):
    if kep_gioi_han <= 0:
        return anh.copy()

    if cach_cai_dat == "manual":
        return dip.clahe(anh, kep_gioi_han=kep_gioi_han, luoi_o_luoi=kich_thuoc_luoi_o_luoi)

    clahe = cv2.createCLAHE(
        clipLimit=float(kep_gioi_han),
        tileGridSize=tuple(kich_thuoc_luoi_o_luoi),
    )

    if anh.ndim == 2:
        return clahe.apply(anh)

    lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)
    do_sang, kenh_a, kenh_b = cv2.split(lab)
    do_sang = clahe.apply(do_sang)
    da_gop = cv2.merge((do_sang, kenh_a, kenh_b))
    return cv2.cvtColor(da_gop, cv2.COLOR_LAB2BGR)


def dieu_chinh_gamma(anh, gamma=1.0):
    if gamma <= 0:
        raise ValueError("Gamma phai lon hon 0")
    if abs(gamma - 1.0) < 1e-9:
        return anh.copy()

    nghich_dao = 1.0 / float(gamma)
    bang = np.array(
        [((chi_so / 255.0) ** nghich_dao) * 255 for chi_so in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(anh, bang)


def mat_na_unsharp(anh, luong=0.0, ban_kinh=3.0, nguong=0.0):
    if luong <= 0:
        return anh.copy()

    da_lam_mo = cv2.GaussianBlur(anh, (0, 0), sigmaX=float(ban_kinh))
    da_lam_net = cv2.addWeighted(
        anh,
        1.0 + luong,
        da_lam_mo,
        -luong,
        0,
    )

    if nguong <= 0:
        return da_lam_net

    hieu = cv2.absdiff(anh, da_lam_mo)
    if hieu.ndim == 3:
        hieu = hieu.max(axis=2)

    mat_na = (hieu > float(nguong)).astype(np.float32)
    mat_na = cv2.GaussianBlur(mat_na, (0, 0), sigmaX=1.0)
    if anh.ndim == 3:
        mat_na = mat_na[:, :, None]

    tron = (
        da_lam_net.astype(np.float32) * mat_na
        + anh.astype(np.float32) * (1.0 - mat_na)
    )
    return np.clip(tron, 0, 255).astype(np.uint8)


def lanczos_phong_to(anh, ti_le=2):
    ti_le = int(ti_le)
    if ti_le < 1:
        raise ValueError("He so phong to phai >= 1")
    if ti_le == 1:
        return anh.copy()

    return cv2.resize(
        anh,
        None,
        fx=ti_le,
        fy=ti_le,
        interpolation=cv2.INTER_LANCZOS4,
    )


def tien_xu_ly(
    anh,
    phuong_phap_khu_nhieu="median",
    cuong_do_khu_nhieu=3,
    kep_clahe=2.0,
    gamma=1.0,
    cach_cai_dat="opencv",
):
    ket_qua = khu_nhieu(
        anh,
        phuong_phap=phuong_phap_khu_nhieu,
        cuong_do=cuong_do_khu_nhieu,
        cach_cai_dat=cach_cai_dat,
    )
    ket_qua = tang_cuong_tuong_phan(
        ket_qua,
        kep_gioi_han=kep_clahe,
        cach_cai_dat=cach_cai_dat,
    )
    ket_qua = dieu_chinh_gamma(ket_qua, gamma=gamma)
    return ket_qua
