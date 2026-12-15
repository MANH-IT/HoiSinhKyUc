"""Cai dat thu cong cac thuat toan xu ly anh co ban bang NumPy.

Muc dich: the hien nguyen ly mon Xu ly anh (convolution, median, histogram,
CLAHE, morphology, Sobel) thay vi chi goi API OpenCV. Cac ham loc va morphology
giu dtype cua anh dau vao (uint8, float, bool); rieng convolution va cac ham
gradient tra ve float64 de khong mat thong tin.
"""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


_CAC_CHE_DO_DEM = {
    "constant": "constant",
    "zero": "constant",
    "zeros": "constant",
    "edge": "edge",
    "replicate": "edge",
    "reflect": "reflect",
    "symmetric": "symmetric",
    "wrap": "wrap",
    "circular": "wrap",
}


def _nhu_thuc(anh):
    return np.asarray(anh).astype(np.float64)


def _kep_uint8(mang):
    return np.clip(np.rint(mang), 0, 255).astype(np.uint8)


def _xac_thuc_anh(anh):
    mang = np.asarray(anh)
    if mang.ndim not in (2, 3):
        raise ValueError("Anh phai la ma tran 2D hoac 3D")
    if mang.size == 0 or (mang.ndim == 3 and mang.shape[2] == 0):
        raise ValueError("Anh khong duoc rong")
    if not (np.issubdtype(mang.dtype, np.number) or mang.dtype == np.bool_):
        raise TypeError("Anh phai co dtype so hoac bool")
    return mang


def _chuan_hoa_dem(phan_dem):
    if phan_dem is None:
        return "reflect"
    khoa = str(phan_dem).lower()
    if khoa not in _CAC_CHE_DO_DEM:
        raise ValueError(f"Kieu padding khong ho tro: {phan_dem!r}")
    return _CAC_CHE_DO_DEM[khoa]


def _xac_thuc_nhan(nhan):
    cac_trong_so = np.asarray(nhan, dtype=np.float64)
    if cac_trong_so.ndim != 2:
        raise ValueError("Kernel phai la ma tran 2D")
    if cac_trong_so.size == 0:
        raise ValueError("Kernel khong duoc rong")
    return cac_trong_so


def _chuyen_dau_ra(cac_gia_tri, nguon, kep=True):
    nguon = np.asarray(nguon)
    if np.issubdtype(nguon.dtype, np.floating):
        return cac_gia_tri.astype(nguon.dtype, copy=False)
    if nguon.dtype == np.bool_:
        return cac_gia_tri >= 0.5
    if nguon.dtype == np.uint8:
        return _kep_uint8(cac_gia_tri)

    thong_tin = np.iinfo(nguon.dtype)
    if kep:
        cac_gia_tri = np.clip(cac_gia_tri, thong_tin.min, thong_tin.max)
    return np.rint(cac_gia_tri).astype(nguon.dtype)


def _nhu_xam(anh):
    anh = np.asarray(anh)
    if anh.ndim == 2:
        return anh
    if anh.ndim == 3 and anh.shape[2] == 4:
        anh = cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)


def _moi_kenh(anh, ham, *tham_so, **tham_so_khoa):
    mang = np.asarray(anh)
    if mang.ndim == 2:
        return ham(mang, *tham_so, **tham_so_khoa)
    cac_kenh = [
        ham(mang[:, :, chi_so], *tham_so, **tham_so_khoa)
        for chi_so in range(mang.shape[2])
    ]
    return np.stack(cac_kenh, axis=2)


def _kiem_tra_le(kich_thuoc):
    kich_thuoc = int(kich_thuoc)
    if kich_thuoc < 1:
        raise ValueError("Kich thuoc kernel phai >= 1")
    if kich_thuoc % 2 == 0:
        raise ValueError("Kich thuoc kernel phai la so le")
    return kich_thuoc


def _thuc_loc(anh, nhan, phan_dem="reflect", lat=False):
    """Tich chap 2D thuc su (flip=True) hoac tuong quan (flip=False)."""
    cac_trong_so = _xac_thuc_nhan(nhan)
    if lat:
        cac_trong_so = cac_trong_so[::-1, ::-1]

    kh, kw = cac_trong_so.shape
    tren, trai = kh // 2, kw // 2
    duoi, phai = kh - 1 - tren, kw - 1 - trai

    mang = _nhu_thuc(_xac_thuc_anh(anh))
    don = mang.ndim == 2
    if don:
        mang = mang[:, :, None]

    dem = ((tren, duoi), (trai, phai), (0, 0))
    da_dem = np.pad(mang, dem, mode=_chuan_hoa_dem(phan_dem))

    chieu_cao, chieu_rong = mang.shape[:2]
    ra = np.zeros_like(mang)
    for dy in range(kh):
        for dx in range(kw):
            trong_so = cac_trong_so[dy, dx]
            if trong_so == 0.0:
                continue
            ra += da_dem[dy:dy + chieu_cao, dx:dx + chieu_rong, :] * trong_so

    if don:
        ra = ra[:, :, 0]
    return ra


def _xac_thuc_1d_nhan(nhan, ten):
    cac_trong_so = np.asarray(nhan, dtype=np.float64).ravel()
    if cac_trong_so.size == 0:
        raise ValueError(f"Kernel {ten} khong duoc rong")
    return cac_trong_so


def tich_chap_tach_duoc(anh, kx, ky, phan_dem="reflect"):
    """Tich chap tach duoc: ket qua bang convolution(image, np.outer(ky, kx)).

    Nhan 2D K = ky kx^T (vd. Gauss, box, Sobel) cho phep thay 1 luot 2D
    (kh * kw phep nhan/pixel) bang 2 luot 1D (kh + kw phep nhan/pixel):
    luot 1 tich chap theo hang voi kx, luot 2 tich chap theo cot voi ky.
    Dem bien giong _thuc_loc (dem ca hai truc truoc, cung kieu `padding`),
    ho tro anh xam (H, W) va anh nhieu kenh (H, W, C); tra ve float64.
    """
    wx = _xac_thuc_1d_nhan(kx, "kx")[::-1]
    wy = _xac_thuc_1d_nhan(ky, "ky")[::-1]
    kh, kw = wy.size, wx.size
    tren, trai = kh // 2, kw // 2
    duoi, phai = kh - 1 - tren, kw - 1 - trai

    mang = _nhu_thuc(_xac_thuc_anh(anh))
    don = mang.ndim == 2
    if don:
        mang = mang[:, :, None]

    dem = ((tren, duoi), (trai, phai), (0, 0))
    da_dem = np.pad(mang, dem, mode=_chuan_hoa_dem(phan_dem))

    chieu_cao, chieu_rong = mang.shape[:2]
    # Luot 1: theo hang (truc x) tren toan bo chieu cao da dem.
    cac_hang = np.zeros((da_dem.shape[0], chieu_rong, da_dem.shape[2]))
    for dx in range(kw):
        if wx[dx] != 0.0:
            cac_hang += da_dem[:, dx:dx + chieu_rong, :] * wx[dx]
    # Luot 2: theo cot (truc y).
    ra = np.zeros_like(mang)
    for dy in range(kh):
        if wy[dy] != 0.0:
            ra += cac_hang[dy:dy + chieu_cao, :, :] * wy[dy]

    if don:
        ra = ra[:, :, 0]
    return ra


def tich_chap(anh, nhan, phan_dem="reflect"):
    """Tich chap 2D thuc su (lat kernel), tra ve float64."""
    return _thuc_loc(anh, nhan, phan_dem=phan_dem, lat=True)


def tuong_quan(anh, nhan, phan_dem="reflect"):
    """Tuong quan 2D (khong lat kernel), tra ve float64."""
    return _thuc_loc(anh, nhan, phan_dem=phan_dem, lat=False)


def tich_chap2d(anh, nhan, phan_dem="reflect"):
    """Tich chap 2D (lat kernel) tra ve uint8."""
    return _kep_uint8(tich_chap(anh, nhan, phan_dem=phan_dem))


def loc2d(anh, nhan, phan_dem="reflect"):
    """Tuong quan 2D (khong lat kernel) tra ve uint8, giong cv2.filter2D."""
    return _kep_uint8(tuong_quan(anh, nhan, phan_dem=phan_dem))


def nhan_hop(kich_thuoc):
    kich_thuoc = _kiem_tra_le(kich_thuoc)
    return np.full((kich_thuoc, kich_thuoc), 1.0 / (kich_thuoc * kich_thuoc), dtype=np.float64)


def nhan_gauss_1d(kich_thuoc_nhan=5, sigma=1.0):
    """Vector Gauss 1D chuan hoa (tong = 1); nhan 2D = np.outer(g, g)."""
    kich_thuoc_nhan = _kiem_tra_le(kich_thuoc_nhan)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma phai > 0")

    truc = np.arange(kich_thuoc_nhan, dtype=np.float64) - (kich_thuoc_nhan - 1) / 2.0
    gauss = np.exp(-(truc ** 2) / (2.0 * sigma ** 2))
    gauss /= gauss.sum()
    return gauss


def nhan_gauss(kich_thuoc_nhan=5, sigma=1.0, *, kich_thuoc=None):
    if kich_thuoc is not None:
        kich_thuoc_nhan = kich_thuoc
    gauss = nhan_gauss_1d(kich_thuoc_nhan, sigma)
    return np.outer(gauss, gauss)


def loc_gauss(anh, kich_thuoc_nhan=5, sigma=1.0, phan_dem="reflect", *, kich_thuoc=None):
    if kich_thuoc is not None:
        kich_thuoc_nhan = kich_thuoc
    gauss = nhan_gauss_1d(kich_thuoc_nhan, sigma)
    cac_gia_tri = tich_chap_tach_duoc(anh, gauss, gauss, phan_dem=phan_dem)
    return _chuyen_dau_ra(cac_gia_tri, anh, kep=True)


def lam_mo_gauss(anh, kich_thuoc=5, sigma=1.0, *, kich_thuoc_nhan=None):
    if kich_thuoc_nhan is not None:
        kich_thuoc = kich_thuoc_nhan
    return loc_gauss(anh, kich_thuoc_nhan=kich_thuoc, sigma=sigma)


def lam_mo_gauss_thuc(anh, kich_thuoc=5, sigma=1.0, phan_dem="reflect", *, kich_thuoc_nhan=None):
    if kich_thuoc_nhan is not None:
        kich_thuoc = kich_thuoc_nhan
    gauss = nhan_gauss_1d(kich_thuoc, sigma)
    return tich_chap_tach_duoc(anh, gauss, gauss, phan_dem=phan_dem)


def lam_mo_hop(anh, kich_thuoc=3, *, kich_thuoc_nhan=None):
    if kich_thuoc_nhan is not None:
        kich_thuoc = kich_thuoc_nhan
    kich_thuoc = _kiem_tra_le(kich_thuoc)
    so_mot = np.full(kich_thuoc, 1.0 / kich_thuoc)
    return _kep_uint8(tich_chap_tach_duoc(anh, so_mot, so_mot))


def loc_trung_vi(anh, kich_thuoc_nhan=3, phan_dem="edge", *, kich_thuoc=None):
    if kich_thuoc is not None:
        kich_thuoc_nhan = kich_thuoc
    kich_thuoc_nhan = _kiem_tra_le(kich_thuoc_nhan)
    ban_kinh = kich_thuoc_nhan // 2

    mang = _xac_thuc_anh(anh)
    don = mang.ndim == 2
    if don:
        mang = mang[:, :, None]

    dem = ((ban_kinh, ban_kinh), (ban_kinh, ban_kinh), (0, 0))
    da_dem = np.pad(mang, dem, mode=_chuan_hoa_dem(phan_dem))
    cac_cua_so = sliding_window_view(da_dem, (kich_thuoc_nhan, kich_thuoc_nhan), axis=(0, 1))
    cac_trung_vi = np.median(cac_cua_so, axis=(-2, -1))

    if don:
        cac_trung_vi = cac_trung_vi[:, :, 0]
    return _chuyen_dau_ra(cac_trung_vi, anh, kep=True)


def luoc_do(anh):
    xam = _nhu_xam(anh)
    return np.bincount(xam.ravel(), minlength=256).astype(np.int64)


def _can_bang_xam(xam):
    luoc_do_tam = np.bincount(xam.ravel(), minlength=256).astype(np.float64)
    tong = luoc_do_tam.sum()
    if tong == 0:
        return xam.copy()

    cdf = np.cumsum(luoc_do_tam)
    toi_thieu_cdf = cdf[luoc_do_tam > 0][0]
    mau_so = tong - toi_thieu_cdf
    if mau_so <= 0:
        return xam.copy()

    lut = np.clip((cdf - toi_thieu_cdf) / mau_so * 255.0, 0, 255)
    return _kep_uint8(lut[xam])


def _can_bang_uint8_khong(mang):
    if np.issubdtype(mang.dtype, np.floating):
        toi_thieu = float(np.nanmin(mang))
        toi_da = float(np.nanmax(mang))
    else:
        thong_tin = np.iinfo(mang.dtype)
        toi_thieu, toi_da = float(thong_tin.min), float(thong_tin.max)

    if toi_da <= toi_thieu:
        return mang.copy()

    da_co_gian = (mang.astype(np.float64) - toi_thieu) / (toi_da - toi_thieu) * 255.0
    da_can_bang = can_bang_luoc_do(_kep_uint8(da_co_gian))
    da_phuc_che = da_can_bang.astype(np.float64) / 255.0 * (toi_da - toi_thieu) + toi_thieu

    if np.issubdtype(mang.dtype, np.floating):
        return da_phuc_che.astype(mang.dtype)
    thong_tin = np.iinfo(mang.dtype)
    return np.clip(np.rint(da_phuc_che), thong_tin.min, thong_tin.max).astype(mang.dtype)


def can_bang_luoc_do(anh):
    """Can bang histogram. Anh mau: can bang kenh V trong HSV."""
    mang = _xac_thuc_anh(anh)
    if mang.dtype != np.uint8:
        return _can_bang_uint8_khong(mang)
    if mang.ndim == 2:
        return _can_bang_xam(mang)

    hsv = cv2.cvtColor(mang, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = _can_bang_xam(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _cac_lut_o_luoi(xam, kep_gioi_han, luoi_o_luoi):
    chieu_cao, chieu_rong = xam.shape
    y_o_luoi, x_o_luoi = luoi_o_luoi
    y_o_luoi = max(1, int(y_o_luoi))
    x_o_luoi = max(1, int(x_o_luoi))

    cac_canh_hang = np.linspace(0, chieu_cao, y_o_luoi + 1).astype(int)
    cac_canh_cot = np.linspace(0, chieu_rong, x_o_luoi + 1).astype(int)

    cac_lut = np.zeros((y_o_luoi, x_o_luoi, 256), dtype=np.float64)
    for i in range(y_o_luoi):
        for j in range(x_o_luoi):
            o_luoi = xam[cac_canh_hang[i]:cac_canh_hang[i + 1], cac_canh_cot[j]:cac_canh_cot[j + 1]]
            if o_luoi.size == 0:
                cac_lut[i, j] = np.arange(256)
                continue

            luoc_do_tam = np.bincount(o_luoi.ravel(), minlength=256).astype(np.float64)
            gioi_han = max(1.0, float(kep_gioi_han) * o_luoi.size / 256.0)
            da_kep = np.minimum(luoc_do_tam, gioi_han)
            du = luoc_do_tam.sum() - da_kep.sum()
            if du > 0:
                da_kep += du / 256.0

            cdf = np.cumsum(da_kep)
            tong = cdf[-1]
            if tong <= 0:
                cac_lut[i, j] = np.arange(256)
            else:
                cac_lut[i, j] = np.clip(cdf / tong * 255.0, 0, 255)
    return cac_lut


def _xam_clahe(xam, kep_gioi_han=2.0, luoi_o_luoi=(8, 8)):
    chieu_cao, chieu_rong = xam.shape
    y_o_luoi, x_o_luoi = max(1, int(luoi_o_luoi[0])), max(1, int(luoi_o_luoi[1]))
    cac_lut = _cac_lut_o_luoi(xam, kep_gioi_han, (y_o_luoi, x_o_luoi))

    gy = (np.arange(chieu_cao) + 0.5) * y_o_luoi / chieu_cao - 0.5
    gx = (np.arange(chieu_rong) + 0.5) * x_o_luoi / chieu_rong - 0.5

    y0 = np.floor(gy).astype(int)
    x0 = np.floor(gx).astype(int)
    wy = np.clip(gy - y0, 0.0, 1.0)
    wx = np.clip(gx - x0, 0.0, 1.0)

    y0c = np.clip(y0, 0, y_o_luoi - 1)
    x0c = np.clip(x0, 0, x_o_luoi - 1)
    y1c = np.clip(y0 + 1, 0, y_o_luoi - 1)
    x1c = np.clip(x0 + 1, 0, x_o_luoi - 1)

    Y0 = y0c[:, None]
    Y1 = y1c[:, None]
    X0 = x0c[None, :]
    X1 = x1c[None, :]
    WY = wy[:, None]
    WX = wx[None, :]
    chi_so = xam.astype(int)

    v00 = cac_lut[Y0, X0, chi_so]
    v01 = cac_lut[Y0, X1, chi_so]
    v10 = cac_lut[Y1, X0, chi_so]
    v11 = cac_lut[Y1, X1, chi_so]

    ra = (
        v00 * (1 - WY) * (1 - WX)
        + v01 * (1 - WY) * WX
        + v10 * WY * (1 - WX)
        + v11 * WY * WX
    )
    return _kep_uint8(ra)


def clahe(anh, kep_gioi_han=2.0, luoi_o_luoi=(8, 8)):
    """CLAHE thu cong. Anh mau: ap dung tren kenh L cua LAB."""
    mang = np.asarray(anh)
    if mang.ndim == 2:
        return _xam_clahe(mang, kep_gioi_han, luoi_o_luoi)

    lab = cv2.cvtColor(mang, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _xam_clahe(lab[:, :, 0], kep_gioi_han, luoi_o_luoi)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


_SOBEL_X = np.array(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    dtype=np.float64,
)
_SOBEL_Y = _SOBEL_X.T.copy()
# Sobel tach duoc: _SOBEL_X = outer([1, 2, 1], [-1, 0, 1]).
_MUOT_SOBEL = np.array([1.0, 2.0, 1.0])
_CHENH_LECH_SOBEL = np.array([-1.0, 0.0, 1.0])


def cac_gradient_sobel(anh, phan_dem="reflect"):
    """Tra ve (gx, gy) float64, giong cv2.Sobel voi ksize=3 (CV_64F)."""
    xam = _nhu_thuc(_nhu_xam(anh))
    # Tuong quan voi K = tich chap voi K lat -> dao nguoc vector 1D.
    gx = tich_chap_tach_duoc(xam, _CHENH_LECH_SOBEL[::-1], _MUOT_SOBEL[::-1], phan_dem=phan_dem)
    gy = tich_chap_tach_duoc(xam, _MUOT_SOBEL[::-1], _CHENH_LECH_SOBEL[::-1], phan_dem=phan_dem)
    return gx, gy


def bien_do_sobel(anh, phan_dem="reflect"):
    gx, gy = cac_gradient_sobel(anh, phan_dem=phan_dem)
    return _kep_uint8(np.sqrt(gx ** 2 + gy ** 2))


def phat_hien_canh_sobel(anh, chuan_hoa=True, tra_ve_cac_gradient=False, phan_dem="reflect"):
    """Do bien Sobel; normalize=True tra uint8 0..255, nguoc lai tra float64."""
    mang = _xac_thuc_anh(anh)
    gx, gy = cac_gradient_sobel(mang, phan_dem=phan_dem)
    bien_do = np.sqrt(gx ** 2 + gy ** 2)

    if chuan_hoa:
        dinh = float(bien_do.max()) if bien_do.size else 0.0
        if dinh > 0:
            bien_do = bien_do / dinh * 255.0
        ket_qua = _kep_uint8(bien_do)
    else:
        ket_qua = bien_do.astype(np.float64, copy=False)

    if tra_ve_cac_gradient:
        return gx, gy, ket_qua
    return ket_qua


def _nhu_cau_truc(nhan):
    if np.ndim(nhan) == 0:
        kich_thuoc = int(nhan)
        if kich_thuoc < 1:
            raise ValueError("Kich thuoc kernel phai >= 1")
        return np.ones((kich_thuoc, kich_thuoc), dtype=bool)

    cau_truc = np.asarray(nhan)
    if cau_truc.ndim != 2 or cau_truc.size == 0:
        raise ValueError("Kernel morphology phai la ma tran 2D khac rong")
    cau_truc = cau_truc != 0
    if not cau_truc.any():
        raise ValueError("Kernel morphology phai co it nhat mot phan tu khac 0")
    return cau_truc


def _xam_hinh_thai(xam, cau_truc, che_do, so_vong, phan_dem="edge"):
    mang = _nhu_thuc(xam)
    cau_truc = _nhu_cau_truc(cau_truc)
    kh, kw = cau_truc.shape
    tren, trai = kh // 2, kw // 2
    dem = ((tren, kh - 1 - tren), (trai, kw - 1 - trai))
    phan_dem = _chuan_hoa_dem(phan_dem)

    ra = mang
    for _ in range(max(1, int(so_vong))):
        da_dem = np.pad(ra, dem, mode=phan_dem)
        cac_cua_so = sliding_window_view(da_dem, (kh, kw))
        if che_do == "dilate":
            da_chon = np.where(cau_truc[None, None, :, :], cac_cua_so, -np.inf)
            ra = da_chon.max(axis=(-2, -1))
        else:
            da_chon = np.where(cau_truc[None, None, :, :], cac_cua_so, np.inf)
            ra = da_chon.min(axis=(-2, -1))
    return ra


def _hinh_thai(anh, nhan, che_do, so_vong, phan_dem="edge"):
    mang = _xac_thuc_anh(anh)
    cau_truc = _nhu_cau_truc(nhan)
    cac_gia_tri = _moi_kenh(
        mang,
        lambda kenh: _xam_hinh_thai(
            kenh, cau_truc, che_do, so_vong, phan_dem
        ),
    )
    return _chuyen_dau_ra(cac_gia_tri, mang, kep=True)


def phep_an_mon(anh, kich_thuoc_nhan=3, so_vong=1, phan_dem="edge"):
    return _hinh_thai(anh, kich_thuoc_nhan, "erode", so_vong, phan_dem)


def phep_gian_no(anh, kich_thuoc_nhan=3, so_vong=1, phan_dem="edge"):
    return _hinh_thai(anh, kich_thuoc_nhan, "dilate", so_vong, phan_dem)


def an_mon(anh, nhan=3, so_vong=1):
    return phep_an_mon(anh, kich_thuoc_nhan=nhan, so_vong=so_vong)


def gian_no(anh, nhan=3, so_vong=1):
    return phep_gian_no(anh, kich_thuoc_nhan=nhan, so_vong=so_vong)


def phep_mo(anh, nhan=3, so_vong=1):
    return phep_gian_no(
        phep_an_mon(anh, kich_thuoc_nhan=nhan, so_vong=so_vong),
        kich_thuoc_nhan=nhan,
        so_vong=so_vong,
    )


def phep_dong(anh, nhan=3, so_vong=1):
    return phep_an_mon(
        phep_gian_no(anh, kich_thuoc_nhan=nhan, so_vong=so_vong),
        kich_thuoc_nhan=nhan,
        so_vong=so_vong,
    )


def gradient_hinh_thai(anh, nhan=3):
    mang = _xac_thuc_anh(anh)
    cac_gia_tri = _nhu_thuc(phep_gian_no(mang, kich_thuoc_nhan=nhan)) - _nhu_thuc(
        phep_an_mon(mang, kich_thuoc_nhan=nhan)
    )
    return _chuyen_dau_ra(cac_gia_tri, mang, kep=True)


def mu_tren(anh, nhan=3):
    mang = _xac_thuc_anh(anh)
    cac_gia_tri = _nhu_thuc(mang) - _nhu_thuc(phep_mo(mang, nhan))
    return _chuyen_dau_ra(cac_gia_tri, mang, kep=True)


def mu_den(anh, nhan=3):
    mang = _xac_thuc_anh(anh)
    cac_gia_tri = _nhu_thuc(phep_dong(mang, nhan)) - _nhu_thuc(mang)
    return _chuyen_dau_ra(cac_gia_tri, mang, kep=True)
