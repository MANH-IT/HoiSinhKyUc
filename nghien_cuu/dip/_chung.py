import numpy as np


def xac_thuc(anh, *, ten="image", cac_kenh=None):
    mang = np.asarray(anh)
    if mang.ndim not in (2, 3):
        raise ValueError(f"{ten} phai la anh 2D hoac 3D")
    if mang.ndim == 3 and mang.shape[2] not in (1, 3):
        raise ValueError(f"{ten} phai co 1 hoac 3 kenh mau")
    if mang.shape[0] == 0 or mang.shape[1] == 0:
        raise ValueError(f"{ten} khong duoc rong")
    if mang.ndim == 3 and mang.shape[2] == 0:
        raise ValueError(f"{ten} khong duoc rong")
    if mang.dtype == np.bool_ or not np.issubdtype(mang.dtype, np.number):
        raise TypeError(f"{ten} phai co kieu so")
    if np.issubdtype(mang.dtype, np.complexfloating):
        raise TypeError(f"{ten} khong ho tro so phuc")
    if cac_kenh is not None and (mang.ndim != 3 or mang.shape[2] != cac_kenh):
        raise ValueError(f"{ten} phai co {cac_kenh} kenh mau")
    if mang.dtype != np.uint8 and not np.issubdtype(mang.dtype, np.floating):
        raise TypeError(f"{ten} ho tro uint8 hoac float")
    return mang


def la_thuc(mang):
    return np.issubdtype(mang.dtype, np.floating)


def sang_cac_muc_do_thuc(anh, *, ten="image"):
    mang = xac_thuc(anh, ten=ten)
    cac_gia_tri = mang.astype(np.float64)
    if la_thuc(mang):
        if not np.isfinite(cac_gia_tri).all():
            raise ValueError(f"{ten} chua gia tri khong huu han")
        if cac_gia_tri.min() < 0.0 or cac_gia_tri.max() > 1.0:
            raise ValueError(f"{ten} float phai nam trong [0, 1]")
        return cac_gia_tri * 255.0
    return cac_gia_tri


def tu_cac_muc_do(cac_gia_tri, mau, *, kieu_du_lieu_dau_ra=None):
    cac_gia_tri = np.asarray(cac_gia_tri, dtype=np.float64)
    if kieu_du_lieu_dau_ra is None:
        muc_tieu = np.uint8 if mau.dtype == np.uint8 else np.float64
    else:
        muc_tieu = np.dtype(kieu_du_lieu_dau_ra)
    if muc_tieu == np.uint8:
        return np.clip(np.rint(cac_gia_tri), 0, 255).astype(np.uint8)
    if np.issubdtype(muc_tieu, np.floating):
        return np.clip(cac_gia_tri / 255.0, 0.0, 1.0).astype(muc_tieu)
    raise ValueError("output_dtype phai la uint8 hoac kieu float")


def thuc_duong(gia_tri, *, ten):
    so = float(gia_tri)
    if not np.isfinite(so) or so <= 0.0:
        raise ValueError(f"{ten} phai lon hon 0")
    return so


def thuc_khong_am(gia_tri, *, ten):
    so = float(gia_tri)
    if not np.isfinite(so) or so < 0.0:
        raise ValueError(f"{ten} phai khong am")
    return so


def nguyen_duong(gia_tri, *, ten):
    so = int(gia_tri)
    if so < 1:
        raise ValueError(f"{ten} phai >= 1")
    return so


def thu_tu_kenh(gia_tri):
    thu_tu = str(gia_tri).lower()
    if thu_tu not in ("rgb", "bgr"):
        raise ValueError("channel_order phai la 'rgb' hoac 'bgr'")
    return thu_tu


def che_do_dem(gia_tri):
    che_do = str(gia_tri).lower()
    if che_do not in ("reflect", "edge", "constant"):
        raise ValueError("padding phai la 'reflect', 'edge' hoac 'constant'")
    return che_do
