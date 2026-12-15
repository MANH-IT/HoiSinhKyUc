from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from nghien_cuu.dip import _chung
from nghien_cuu.dip.bo_loc import cac_muc_do_lam_mo
from nghien_cuu.dip.gamma import dung_gamma


def _anh_uint8(anh):
    cac_muc_do = _chung.sang_cac_muc_do_thuc(anh)
    mau = np.asarray(0, dtype=np.uint8)
    return _chung.tu_cac_muc_do(cac_muc_do, mau)


def _phuc_che_giong(mang, mau):
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang)
    return _chung.tu_cac_muc_do(cac_muc_do, mau)


def _che_do_pil(mang):
    return "L" if mang.ndim == 2 else "RGB"


def _lay_mau_lai(ten):
    cac_ten = {
        "NEAREST": Image.Resampling.NEAREST,
        "BILINEAR": Image.Resampling.BILINEAR,
        "BICUBIC": Image.Resampling.BICUBIC,
        "LANCZOS": Image.Resampling.LANCZOS,
    }
    khoa = str(ten).upper()
    if khoa not in cac_ten:
        raise ValueError("resampling khong hop le")
    return cac_ten[khoa]


def them_nhieu_gauss(anh, *, sigma, hat_giong):
    mang = _chung.xac_thuc(anh, ten="image")
    sigma = _chung.thuc_khong_am(sigma, ten="sigma")
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    if sigma == 0.0:
        return mang.copy()
    bo_sinh_ngau_nhien = np.random.default_rng(int(hat_giong))
    anh_nhieu = cac_muc_do + bo_sinh_ngau_nhien.normal(0.0, sigma, size=cac_muc_do.shape)
    return _chung.tu_cac_muc_do(anh_nhieu, mang)


def suy_giam_lam_mo_gauss(anh, *, sigma, ban_kinh=None):
    mang = _chung.xac_thuc(anh, ten="image")
    sigma = _chung.thuc_duong(sigma, ten="sigma")
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    da_lam_mo = cac_muc_do_lam_mo(cac_muc_do, sigma=sigma, ban_kinh=ban_kinh)
    return _chung.tu_cac_muc_do(da_lam_mo, mang)


def them_cac_vet_xuoc(
    anh,
    *,
    so_luong,
    khoang_chieu_rong,
    khoang_do_dai,
    khoang_cuong_do,
    hat_giong,
):
    mang = _chung.xac_thuc(anh, ten="image")
    so_luong = int(so_luong)
    if so_luong < 0:
        raise ValueError("count khong duoc am")
    if len(khoang_chieu_rong) != 2 or len(khoang_do_dai) != 2:
        raise ValueError("range cua scratch phai co 2 phan tu")
    if int(khoang_chieu_rong[0]) < 1 or int(khoang_chieu_rong[1]) < int(khoang_chieu_rong[0]):
        raise ValueError("width_range khong hop le")
    if float(khoang_do_dai[0]) <= 0.0 or float(khoang_do_dai[1]) < float(khoang_do_dai[0]):
        raise ValueError("length_range khong hop le")
    if float(khoang_cuong_do[0]) < 0.0 or float(khoang_cuong_do[1]) < float(khoang_cuong_do[0]):
        raise ValueError("intensity_range khong hop le")

    bo_sinh_ngau_nhien = np.random.default_rng(int(hat_giong))
    chieu_cao, chieu_rong = mang.shape[:2]
    sang = Image.new("L", (chieu_rong, chieu_cao), 0)
    toi = Image.new("L", (chieu_rong, chieu_cao), 0)
    ve_sang = ImageDraw.Draw(sang)
    ve_toi = ImageDraw.Draw(toi)
    cac_chi_tiet = []
    tham_chieu = float(min(chieu_cao, chieu_rong))

    for _ in range(so_luong):
        x0 = int(bo_sinh_ngau_nhien.integers(0, chieu_rong))
        y0 = int(bo_sinh_ngau_nhien.integers(0, chieu_cao))
        goc = float(bo_sinh_ngau_nhien.uniform(0.0, 2.0 * np.pi))
        px_do_dai = max(1.0, float(bo_sinh_ngau_nhien.uniform(*khoang_do_dai)) * tham_chieu)
        x1 = x0 + np.cos(goc) * px_do_dai
        y1 = y0 + np.sin(goc) * px_do_dai
        chieu_rong_dong = int(bo_sinh_ngau_nhien.integers(int(khoang_chieu_rong[0]), int(khoang_chieu_rong[1]) + 1))
        cuong_do = int(
            bo_sinh_ngau_nhien.integers(
                max(1, int(round(float(khoang_cuong_do[0])))),
                max(2, int(round(float(khoang_cuong_do[1]))) + 1),
            )
        )
        dau = 1 if bo_sinh_ngau_nhien.random() < 0.5 else -1
        muc_tieu = ve_sang if dau > 0 else ve_toi
        muc_tieu.line(
            (x0, y0, float(x1), float(y1)),
            fill=cuong_do,
            width=chieu_rong_dong,
        )
        cac_chi_tiet.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": round(float(x1), 3),
                "y1": round(float(y1), 3),
                "angle_deg": round(np.degrees(goc) % 360.0, 3),
                "length_px": round(px_do_dai, 3),
                "width": chieu_rong_dong,
                "intensity": cuong_do,
                "sign": dau,
            }
        )

    mat_na_sang = np.asarray(sang, dtype=np.float64)
    mat_na_toi = np.asarray(toi, dtype=np.float64)
    mat_na = (np.maximum(mat_na_sang, mat_na_toi) > 0).astype(np.uint8) * 255
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    if cac_muc_do.ndim == 3:
        cac_gia_tri_sang = mat_na_sang[:, :, None]
        cac_gia_tri_toi = mat_na_toi[:, :, None]
    else:
        cac_gia_tri_sang = mat_na_sang
        cac_gia_tri_toi = mat_na_toi
    bi_hong = np.clip(cac_muc_do + cac_gia_tri_sang - cac_gia_tri_toi, 0.0, 255.0)
    return _chung.tu_cac_muc_do(bi_hong, mang), mat_na, cac_chi_tiet


def tao_mat_na_thieu(anh, *, so_luong, khoang_dien_tich, khoang_do_bat_thuong, hat_giong):
    mang = _chung.xac_thuc(anh, ten="image")
    so_luong = int(so_luong)
    if so_luong < 0:
        raise ValueError("count khong duoc am")
    if len(khoang_dien_tich) != 2 or len(khoang_do_bat_thuong) != 2:
        raise ValueError("range cua mask phai co 2 phan tu")
    if float(khoang_dien_tich[0]) <= 0.0 or float(khoang_dien_tich[1]) < float(khoang_dien_tich[0]):
        raise ValueError("area_range khong hop le")
    if not 0.0 <= float(khoang_do_bat_thuong[0]) <= float(khoang_do_bat_thuong[1]) < 1.0:
        raise ValueError("irregularity_range khong hop le")

    bo_sinh_ngau_nhien = np.random.default_rng(int(hat_giong))
    chieu_cao, chieu_rong = mang.shape[:2]
    khung_ve = Image.new("L", (chieu_rong, chieu_cao), 0)
    ve = ImageDraw.Draw(khung_ve)
    cac_chi_tiet = []

    for _ in range(so_luong):
        ty_phan = float(bo_sinh_ngau_nhien.uniform(*khoang_dien_tich))
        ban_kinh = max(1.0, np.sqrt(ty_phan * chieu_cao * chieu_rong / np.pi))
        x_tam = float(bo_sinh_ngau_nhien.uniform(0.0, chieu_rong))
        y_tam = float(bo_sinh_ngau_nhien.uniform(0.0, chieu_cao))
        do_bat_thuong = float(bo_sinh_ngau_nhien.uniform(*khoang_do_bat_thuong))
        so_luong_cac_diem = int(bo_sinh_ngau_nhien.integers(6, 13))
        cac_goc = (
            np.linspace(0.0, 2.0 * np.pi, so_luong_cac_diem, endpoint=False)
            + bo_sinh_ngau_nhien.uniform(0.0, 2.0 * np.pi / so_luong_cac_diem)
        )
        cac_ban_kinh = ban_kinh * bo_sinh_ngau_nhien.uniform(
            1.0 - do_bat_thuong,
            1.0 + do_bat_thuong,
            size=so_luong_cac_diem,
        )
        cac_diem = [
            (
                x_tam + np.cos(goc) * khoang_cach,
                y_tam + np.sin(goc) * khoang_cach,
            )
            for goc, khoang_cach in zip(cac_goc, cac_ban_kinh)
        ]
        ve.polygon(cac_diem, fill=255)
        cac_chi_tiet.append(
            {
                "center_x": round(x_tam, 3),
                "center_y": round(y_tam, 3),
                "radius_px": round(float(ban_kinh), 3),
                "area_fraction": round(ty_phan, 6),
                "irregularity": round(do_bat_thuong, 6),
                "points": so_luong_cac_diem,
            }
        )

    return np.asarray(khung_ve, dtype=np.uint8), cac_chi_tiet


def ap_dung_mat_na_thieu(anh, mat_na, *, muc_do_to_day, sigma_nhieu=0.0, hat_giong=0):
    mang = _chung.xac_thuc(anh, ten="image")
    mang_mat_na = np.asarray(mat_na)
    if mang_mat_na.ndim != 2 or mang_mat_na.shape != mang.shape[:2]:
        raise ValueError("mask phai co cung kich thuoc khong gian")
    if mang_mat_na.dtype == np.bool_:
        cac_gia_tri_mat_na = mang_mat_na.astype(np.float64) * 255.0
    elif np.issubdtype(mang_mat_na.dtype, np.number):
        cac_gia_tri_mat_na = mang_mat_na.astype(np.float64)
    else:
        raise TypeError("mask phai la mang so")
    if cac_gia_tri_mat_na.min() < 0.0 or cac_gia_tri_mat_na.max() > 255.0:
        raise ValueError("mask phai nam trong [0, 255]")

    muc_do_to_day = float(muc_do_to_day)
    if not 0.0 <= muc_do_to_day <= 255.0:
        raise ValueError("fill_level phai nam trong [0, 255]")
    sigma_nhieu = _chung.thuc_khong_am(sigma_nhieu, ten="noise_sigma")
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    alpha = cac_gia_tri_mat_na / 255.0
    if cac_muc_do.ndim == 3:
        alpha = alpha[:, :, None]
    bo_sinh_ngau_nhien = np.random.default_rng(int(hat_giong))
    phan_lap = np.full_like(cac_muc_do, muc_do_to_day)
    if sigma_nhieu > 0.0:
        phan_lap += bo_sinh_ngau_nhien.normal(0.0, sigma_nhieu, size=phan_lap.shape)
    ket_hop = cac_muc_do * (1.0 - alpha) + phan_lap * alpha
    return _chung.tu_cac_muc_do(ket_hop, mang)


def ap_dung_phai_mau(anh, *, do_sang, tuong_phan, gamma):
    mang = _chung.xac_thuc(anh, ten="image")
    do_sang = _chung.thuc_duong(do_sang, ten="brightness")
    tuong_phan = _chung.thuc_duong(tuong_phan, ten="contrast")
    gamma = _chung.thuc_duong(gamma, ten="gamma")
    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    da_dieu_chinh = (cac_muc_do - 127.5) * tuong_phan + 127.5
    da_dieu_chinh *= do_sang
    da_chuan_hoa = np.clip(da_dieu_chinh / 255.0, 0.0, 1.0)
    da_hieu_chinh = dung_gamma(da_chuan_hoa, gamma=gamma)
    return _chung.tu_cac_muc_do(_chung.sang_cac_muc_do_thuc(da_hieu_chinh), mang)


def nen_du_lieu_jpeg(anh, *, chat_luong, lay_mau_con=2):
    mang = _chung.xac_thuc(anh, ten="image")
    chat_luong = int(chat_luong)
    if not 1 <= chat_luong <= 100:
        raise ValueError("quality phai nam trong [1, 100]")
    if int(lay_mau_con) not in (0, 1, 2):
        raise ValueError("subsampling phai la 0, 1 hoac 2")

    uint8 = _anh_uint8(mang)
    che_do = _che_do_pil(uint8)
    bo_dem = BytesIO()
    Image.fromarray(uint8, mode=che_do).save(
        bo_dem,
        format="JPEG",
        quality=chat_luong,
        subsampling=int(lay_mau_con),
    )
    bo_dem.seek(0)
    with Image.open(bo_dem) as da_giai_ma:
        ket_qua = np.asarray(da_giai_ma.convert(che_do))
    return _phuc_che_giong(ket_qua, mang)


def suy_giam_do_phan_giai(anh, *, ti_le, loc_xuong="BILINEAR", loc_phong_len="BICUBIC"):
    mang = _chung.xac_thuc(anh, ten="image")
    ti_le = float(ti_le)
    if ti_le <= 0.0 or ti_le > 1.0:
        raise ValueError("scale phai nam trong (0, 1]")
    if ti_le == 1.0:
        return mang.copy()

    uint8 = _anh_uint8(mang)
    che_do = _che_do_pil(uint8)
    chieu_cao, chieu_rong = uint8.shape[:2]
    kich_thuoc_nho = (
        max(1, int(round(chieu_rong * ti_le))),
        max(1, int(round(chieu_cao * ti_le))),
    )
    nguon = Image.fromarray(uint8, mode=che_do)
    giam_mau = nguon.resize(kich_thuoc_nho, resample=_lay_mau_lai(loc_xuong))
    da_phuc_che = giam_mau.resize((chieu_rong, chieu_cao), resample=_lay_mau_lai(loc_phong_len))
    return _phuc_che_giong(np.asarray(da_phuc_che), mang)
