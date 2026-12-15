"""Benchmark phuc che anh: tao suy giam tong hop, chay tung phuong phap va
do PSNR/SSIM so voi anh sach cung cac chi so khong tham chieu.

Cach lam nay tao ground-truth co kiem soat: tu anh sach, them mo + nhieu +
giam tuong phan, sau do do muc phuc hoi cua tung thuat toan.
"""

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from ma_nguon import dip
from ma_nguon.lo import thu_thap_cac_anh
from ma_nguon.va_anh import va_anh
from ma_nguon.tien_ich_io import tai_anh
from ma_nguon.cac_chi_so_do import danh_gia, cac_chi_so_do_tham_chieu_khong
from ma_nguon.tien_xu_ly import tang_cuong_tuong_phan, tien_xu_ly, mat_na_unsharp
from ma_nguon.chat_luong import do_ruc_ro, nhieu, do_net


def _can_bang_luoc_do_opencv(anh):
    if anh.ndim == 2:
        return cv2.equalizeHist(anh)
    hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def so_dang_ky_phuong_phap():
    return {
        "identity": lambda anh: anh.copy(),
        "median_opencv": lambda anh: cv2.medianBlur(anh, 3),
        "median_manual": lambda anh: dip.loc_trung_vi(anh, 3),
        "gaussian_opencv": lambda anh: cv2.GaussianBlur(anh, (5, 5), 1.0),
        "gaussian_manual": lambda anh: dip.lam_mo_gauss(anh, 5, 1.0),
        "clahe_opencv": lambda anh: tang_cuong_tuong_phan(anh, kep_gioi_han=2.0),
        "clahe_manual": lambda anh: dip.clahe(anh, 2.0, (8, 8)),
        "histeq_opencv": _can_bang_luoc_do_opencv,
        "histeq_manual": dip.can_bang_luoc_do,
        "unsharp": lambda anh: mat_na_unsharp(anh, luong=0.8, ban_kinh=1.5),
        "preprocess_opencv": lambda anh: tien_xu_ly(
            anh,
            gamma=1.0,
            cach_cai_dat="opencv",
        ),
        "preprocess_manual": lambda anh: tien_xu_ly(
            anh,
            gamma=1.0,
            cach_cai_dat="manual",
        ),
    }


def cac_phuong_phap_mac_dinh():
    return list(so_dang_ky_phuong_phap())


def lam_suy_giam(
    anh,
    hat_giong=0,
    sigma_lam_mo=1.2,
    sigma_nhieu=12.0,
    tuong_phan=0.7,
    do_sang=-10.0,
):
    mang = np.asarray(anh).astype(np.float64)
    if sigma_lam_mo > 0:
        mang = dip.lam_mo_gauss_thuc(mang, kich_thuoc=5, sigma=sigma_lam_mo)

    mang = (mang - 127.5) * float(tuong_phan) + 127.5 + float(do_sang)

    if sigma_nhieu > 0:
        bo_sinh_ngau_nhien = np.random.default_rng(hat_giong)
        mang = mang + bo_sinh_ngau_nhien.normal(0.0, float(sigma_nhieu), mang.shape)

    return np.clip(np.rint(mang), 0, 255).astype(np.uint8)


def _do(tham_chieu, ket_qua, ms_da_troi_qua):
    cac_gia_tri = danh_gia(tham_chieu, ket_qua)
    cac_gia_tri.update(
        {
            "sharpness": do_net(ket_qua),
            "noise": nhieu(ket_qua),
            "colorfulness": do_ruc_ro(ket_qua),
            "time_ms": ms_da_troi_qua,
        }
    )
    cac_gia_tri.update(cac_chi_so_do_tham_chieu_khong(ket_qua))
    return cac_gia_tri


def danh_gia_cac_anh(
    cac_anh,
    cac_phuong_phap=None,
    hat_giong=0,
    lap_lai=3,
    lam_suy_giam_tham_so=None,
):
    so_dang_ky = so_dang_ky_phuong_phap()
    da_chon = list(cac_phuong_phap) if cac_phuong_phap is not None else list(so_dang_ky)

    khong_ro = [ten for ten in da_chon if ten not in so_dang_ky]
    if khong_ro:
        raise ValueError(f"Phuong phap khong ho tro: {', '.join(khong_ro)}")

    cac_tham_so = dict(lam_suy_giam_tham_so or {})
    cac_tham_so.pop("seed", None)

    cac_hang = []
    for chi_so, tham_chieu in enumerate(cac_anh):
        bi_suy_giam = lam_suy_giam(tham_chieu, hat_giong=hat_giong + chi_so, **cac_tham_so)
        for ten in da_chon:
            ham = so_dang_ky[ten]
            da_troi_qua = []
            ket_qua = None
            for _ in range(max(1, int(lap_lai))):
                bat_dau = time.perf_counter()
                ket_qua = ham(bi_suy_giam.copy())
                da_troi_qua.append((time.perf_counter() - bat_dau) * 1000.0)
            cac_gia_tri = _do(tham_chieu, ket_qua, float(np.median(da_troi_qua)))
            cac_gia_tri["method"] = ten
            cac_gia_tri["image"] = chi_so
            cac_hang.append(cac_gia_tri)
    return cac_hang


def tom_tat_hoa(cac_hang):
    thu_tu = []
    da_nhom = {}
    for hang in cac_hang:
        phuong_phap = hang["method"]
        if phuong_phap not in da_nhom:
            da_nhom[phuong_phap] = []
            thu_tu.append(phuong_phap)
        da_nhom[phuong_phap].append(hang)

    tom_tat = []
    for phuong_phap in thu_tu:
        nhom = da_nhom[phuong_phap]
        phan_tu = {"method": phuong_phap, "images": len(nhom)}
        for khoa in (
            "psnr",
            "ssim",
            "mse",
            "mae",
            "entropy",
            "sharpness",
            "noise",
            "colorfulness",
            "brisque",
            "niqe",
            "time_ms",
        ):
            cac_gia_tri = [hang.get(khoa) for hang in nhom if hang.get(khoa) is not None]
            phan_tu[khoa] = float(np.mean(cac_gia_tri)) if cac_gia_tri else None
        tom_tat.append(phan_tu)
    return tom_tat


def _dinh_dang(gia_tri, chu_so=2):
    if gia_tri is None:
        return "-"
    if isinstance(gia_tri, float) and not np.isfinite(gia_tri):
        return "inf"
    return f"{gia_tri:.{chu_so}f}"


def markdown_dinh_dang(tom_tat):
    tieu_de = (
        "| Method | PSNR (dB) | SSIM | Entropy | Sharpness | Noise "
        "| Colorfulness | BRISQUE | NIQE | Time (ms) |"
    )
    phan_cach = (
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    cac_dong = [tieu_de, phan_cach]
    for hang in tom_tat:
        cac_dong.append(
            "| {method} | {psnr} | {ssim} | {entropy} | {sharpness} "
            "| {noise} | {colorfulness} | {brisque} | {niqe} | {time} |".format(
                method=hang["method"],
                psnr=_dinh_dang(hang.get("psnr")),
                ssim=_dinh_dang(hang.get("ssim"), 4),
                entropy=_dinh_dang(hang.get("entropy"), 3),
                sharpness=_dinh_dang(hang.get("sharpness"), 1),
                noise=_dinh_dang(hang.get("noise")),
                colorfulness=_dinh_dang(hang.get("colorfulness")),
                brisque=_dinh_dang(hang.get("brisque")),
                niqe=_dinh_dang(hang.get("niqe")),
                time=_dinh_dang(hang.get("time_ms"), 1),
            )
        )
    return "\n".join(cac_dong)


def ghi_csv(duong_dan, tom_tat):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    cac_cot_luoi = [
        "method",
        "images",
        "psnr",
        "ssim",
        "mse",
        "mae",
        "entropy",
        "sharpness",
        "noise",
        "colorfulness",
        "brisque",
        "niqe",
        "time_ms",
    ]
    with duong_dan.open("w", encoding="utf-8", newline="") as xu_ly:
        bo_ghi = csv.DictWriter(xu_ly, fieldnames=cac_cot_luoi)
        bo_ghi.writeheader()
        for hang in tom_tat:
            bo_ghi.writerow({khoa: hang.get(khoa) for khoa in cac_cot_luoi})
    return duong_dan


def tai_cac_anh(duong_dan_dau_vao, gioi_han=0, de_quy=False, kich_thuoc_toi_da=0):
    cac_duong_dan = thu_thap_cac_anh(duong_dan_dau_vao, de_quy=de_quy)
    if gioi_han and gioi_han > 0:
        cac_duong_dan = cac_duong_dan[: int(gioi_han)]

    cac_anh = []
    for duong_dan in cac_duong_dan:
        anh = tai_anh(duong_dan)
        if kich_thuoc_toi_da and kich_thuoc_toi_da > 0:
            chieu_cao, chieu_rong = anh.shape[:2]
            ti_le = float(kich_thuoc_toi_da) / max(chieu_cao, chieu_rong)
            if ti_le < 1.0:
                anh = cv2.resize(
                    anh,
                    None,
                    fx=ti_le,
                    fy=ti_le,
                    interpolation=cv2.INTER_AREA,
                )
        cac_anh.append(anh)
    return cac_anh


def chay_danh_gia(
    duong_dan_dau_vao,
    cac_phuong_phap=None,
    hat_giong=0,
    lap_lai=3,
    gioi_han=0,
    de_quy=False,
    kich_thuoc_toi_da=0,
    lam_suy_giam_tham_so=None,
):
    cac_anh = tai_cac_anh(
        duong_dan_dau_vao,
        gioi_han=gioi_han,
        de_quy=de_quy,
        kich_thuoc_toi_da=kich_thuoc_toi_da,
    )
    if not cac_anh:
        raise ValueError(f"Khong tim thay anh trong: {duong_dan_dau_vao}")
    cac_hang = danh_gia_cac_anh(
        cac_anh,
        cac_phuong_phap=cac_phuong_phap,
        hat_giong=hat_giong,
        lap_lai=lap_lai,
        lam_suy_giam_tham_so=lam_suy_giam_tham_so,
    )
    return tom_tat_hoa(cac_hang)


def cac_phuong_phap_va_anh():
    return {
        "telea_opencv": lambda anh, mat_na: va_anh(anh, mat_na, phuong_phap="telea"),
        "ns_opencv": lambda anh, mat_na: va_anh(anh, mat_na, phuong_phap="ns"),
        "fmm_manual": lambda anh, mat_na: va_anh(anh, mat_na, phuong_phap="fmm_manual"),
        "exemplar": lambda anh, mat_na: va_anh(anh, mat_na, phuong_phap="exemplar"),
        "diffusion": lambda anh, mat_na: va_anh(anh, mat_na, phuong_phap="diffusion"),
    }


def mat_na_vet_xuoc_tong_hop(hinh_dang, hat_giong=0):
    chieu_cao, chieu_rong = hinh_dang[:2]
    bo_sinh_ngau_nhien = np.random.default_rng(hat_giong)
    mat_na = np.zeros((chieu_cao, chieu_rong), dtype=np.uint8)
    for _ in range(4):
        y_bat_dau = int(bo_sinh_ngau_nhien.integers(5, max(6, chieu_cao - 5)))
        x_bat_dau = int(bo_sinh_ngau_nhien.integers(5, max(6, chieu_rong // 3)))
        do_dai = int(bo_sinh_ngau_nhien.integers(max(8, chieu_rong // 6), max(9, chieu_rong // 2)))
        x_ket_thuc = min(chieu_rong - 5, x_bat_dau + do_dai)
        y_ket_thuc = int(np.clip(y_bat_dau + bo_sinh_ngau_nhien.integers(-14, 15), 4, chieu_cao - 5))
        cv2.line(mat_na, (x_bat_dau, y_bat_dau), (x_ket_thuc, y_ket_thuc), 255, 2)
    return mat_na


def _vung_mat_na(mat_na):
    cac_diem = np.argwhere(mat_na > 0)
    if cac_diem.size == 0:
        return np.s_[:, :]
    tren = max(0, int(cac_diem[:, 0].min()) - 2)
    duoi = min(mat_na.shape[0], int(cac_diem[:, 0].max()) + 3)
    trai = max(0, int(cac_diem[:, 1].min()) - 2)
    phai = min(mat_na.shape[1], int(cac_diem[:, 1].max()) + 3)
    return np.s_[tren:duoi, trai:phai]


def _psnr_co_mat_na(tham_chieu, ket_qua, mat_na):
    da_chon = mat_na > 0
    hieu = ket_qua[da_chon].astype(np.float64) - tham_chieu[da_chon].astype(np.float64)
    mse = float(np.mean(hieu * hieu)) if da_chon.any() else 0.0
    if mse <= 0.0:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def danh_gia_va_anh(cac_anh, cac_phuong_phap=None, hat_giong=0, lap_lai=1):
    so_dang_ky = cac_phuong_phap_va_anh()
    da_chon = list(cac_phuong_phap) if cac_phuong_phap is not None else list(so_dang_ky)
    khong_ro = [ten for ten in da_chon if ten not in so_dang_ky]
    if khong_ro:
        raise ValueError(f"Phuong phap khong ho tro: {', '.join(khong_ro)}")

    cac_hang = []
    for chi_so, tham_chieu in enumerate(cac_anh):
        tham_chieu = np.asarray(tham_chieu)
        mat_na = mat_na_vet_xuoc_tong_hop(tham_chieu.shape, hat_giong=hat_giong + chi_so)
        vung = _vung_mat_na(mat_na)
        for ten in da_chon:
            da_troi_qua = []
            ket_qua = None
            for _ in range(max(1, int(lap_lai))):
                bat_dau = time.perf_counter()
                ket_qua = so_dang_ky[ten](tham_chieu.copy(), mat_na.copy())
                da_troi_qua.append((time.perf_counter() - bat_dau) * 1000.0)
            day_du = danh_gia(tham_chieu, ket_qua)
            cuc_bo = danh_gia(tham_chieu[vung], ket_qua[vung])
            cac_hang.append(
                {
                    "method": ten,
                    "image": chi_so,
                    "psnr": day_du.get("psnr"),
                    "ssim": day_du.get("ssim"),
                    "masked_psnr": _psnr_co_mat_na(tham_chieu, ket_qua, mat_na),
                    "masked_ssim": cuc_bo.get("ssim"),
                    "time_ms": float(np.median(da_troi_qua)),
                }
            )
    return cac_hang


def tom_tat_va_anh(cac_hang):
    thu_tu = []
    da_nhom = {}
    for hang in cac_hang:
        if hang["method"] not in da_nhom:
            thu_tu.append(hang["method"])
            da_nhom[hang["method"]] = []
        da_nhom[hang["method"]].append(hang)

    tom_tat = []
    for phuong_phap in thu_tu:
        nhom = da_nhom[phuong_phap]
        phan_tu = {"method": phuong_phap, "images": len(nhom)}
        for khoa in ("psnr", "ssim", "masked_psnr", "masked_ssim", "time_ms"):
            cac_gia_tri = [hang[khoa] for hang in nhom if hang.get(khoa) is not None]
            phan_tu[khoa] = float(np.mean(cac_gia_tri)) if cac_gia_tri else None
        tom_tat.append(phan_tu)
    return tom_tat


def markdown_va_anh_dinh_dang(tom_tat):
    cac_dong = [
        "| Method | PSNR (dB) | SSIM | Mask PSNR (dB) | Mask SSIM | Time (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for hang in tom_tat:
        cac_dong.append(
            "| {method} | {psnr} | {ssim} | {masked_psnr} | {masked_ssim} | {time} |".format(
                method=hang["method"],
                psnr=_dinh_dang(hang.get("psnr")),
                ssim=_dinh_dang(hang.get("ssim"), 4),
                masked_psnr=_dinh_dang(hang.get("masked_psnr")),
                masked_ssim=_dinh_dang(hang.get("masked_ssim"), 4),
                time=_dinh_dang(hang.get("time_ms"), 1),
            )
        )
    return "\n".join(cac_dong)


def chay_danh_gia_va_anh(
    duong_dan_dau_vao,
    cac_phuong_phap=None,
    hat_giong=0,
    lap_lai=1,
    gioi_han=0,
    de_quy=False,
    kich_thuoc_toi_da=0,
):
    cac_anh = tai_cac_anh(
        duong_dan_dau_vao,
        gioi_han=gioi_han,
        de_quy=de_quy,
        kich_thuoc_toi_da=kich_thuoc_toi_da,
    )
    if not cac_anh:
        raise ValueError(f"Khong tim thay anh trong: {duong_dan_dau_vao}")
    cac_hang = danh_gia_va_anh(
        cac_anh,
        cac_phuong_phap=cac_phuong_phap,
        hat_giong=hat_giong,
        lap_lai=lap_lai,
    )
    return tom_tat_va_anh(cac_hang)


def ghi_markdown_va_anh(duong_dan, tom_tat):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    noi_dung = (
        "# So sanh phuong phap inpaint\n\n"
        "Mask xoc duoc tao ngau nhien bang `synthetic_scratch_mask`, "
        "giong nhau cho moi phuong phap tren cung mot anh. "
        "Mask PSNR tinh tren cac pixel thuoc mask; Mask SSIM tinh tren hinh "
        "chu nhat bao quanh vung xoc vi SSIM can cau truc 2D.\n\n"
        + markdown_va_anh_dinh_dang(tom_tat)
        + "\n"
    )
    duong_dan.write_text(noi_dung, encoding="utf-8")
    return duong_dan
