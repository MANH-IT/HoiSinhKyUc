import argparse
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

import cv2
import numpy as np

from nghien_cuu.dip.song_phuong import loc_song_phuong
from nghien_cuu.dip.mau import rgb_sang_xam, rgb_sang_hsv
from nghien_cuu.dip.gamma import dung_gamma
from nghien_cuu.dip.nhieu import uoc_luong_nhieu
from nghien_cuu.dip.lam_net import mat_na_unsharp


def _goi_trung_vi(ham, lap_lai=3):
    cac_thoi_luong = []
    ket_qua = None
    for _ in range(lap_lai):
        da_bat_dau = time.perf_counter()
        ket_qua = ham()
        cac_thoi_luong.append((time.perf_counter() - da_bat_dau) * 1000.0)
    return statistics.median(cac_thoi_luong), ket_qua


def _mib_dinh(ham):
    tracemalloc.start()
    ham()
    _, dinh = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dinh / (1024.0 * 1024.0)


def _xam_ngau_nhien(bo_sinh_ngau_nhien, kich_thuoc):
    return bo_sinh_ngau_nhien.integers(0, 256, size=kich_thuoc, dtype=np.uint8)


def _mau_ngau_nhien(bo_sinh_ngau_nhien, kich_thuoc):
    return bo_sinh_ngau_nhien.integers(0, 256, size=(kich_thuoc[0], kich_thuoc[1], 3), dtype=np.uint8)


def danh_gia_mau(bo_sinh_ngau_nhien, cac_kich_thuoc, lap_lai):
    cac_hang = []
    for kich_thuoc in cac_kich_thuoc:
        anh = _mau_ngau_nhien(bo_sinh_ngau_nhien, kich_thuoc)

        def xam_cua_ta():
            return rgb_sang_xam(anh)

        def xam_tham_chieu():
            return cv2.cvtColor(anh, cv2.COLOR_RGB2GRAY)

        ms_cua_ta, cac_cua_ta = _goi_trung_vi(xam_cua_ta, lap_lai)
        ms_tham_chieu, tham_chieu = _goi_trung_vi(xam_tham_chieu, lap_lai)
        delta = np.abs(
            cac_cua_ta.astype(np.int16) - tham_chieu.astype(np.int16)
        )

        def hsv_cua_ta():
            return rgb_sang_hsv(anh)

        def hsv_tham_chieu():
            return cv2.cvtColor(anh, cv2.COLOR_RGB2HSV)

        hsv_ms, hsv = _goi_trung_vi(hsv_cua_ta, lap_lai)
        ms_tham_chieu_hsv, tham_chieu_hsv = _goi_trung_vi(hsv_tham_chieu, lap_lai)
        delta_sac_thai = np.abs(
            np.rint(hsv[:, :, 0] / 2.0) % 180.0
            - tham_chieu_hsv[:, :, 0].astype(np.float64)
        )
        delta_sac_thai = np.minimum(delta_sac_thai, 180.0 - delta_sac_thai)

        cac_hang.append(
            {
                "size": list(kich_thuoc),
                "rgb_to_gray_ours_ms": round(ms_cua_ta, 3),
                "rgb_to_gray_opencv_ms": round(ms_tham_chieu, 3),
                "rgb_to_gray_max_abs_diff": int(delta.max()),
                "rgb_to_hsv_ours_ms": round(hsv_ms, 3),
                "rgb_to_hsv_opencv_ms": round(ms_tham_chieu_hsv, 3),
                "rgb_to_hsv_max_hue_diff": round(float(delta_sac_thai.max()), 3),
            }
        )
    return cac_hang


def danh_gia_song_phuong(bo_sinh_ngau_nhien, cac_kich_thuoc, lap_lai):
    cac_hang = []
    ban_kinh = 2
    khong_gian_sigma = 1.5
    khoang_sigma = 25.0

    for kich_thuoc in cac_kich_thuoc:
        anh = _xam_ngau_nhien(bo_sinh_ngau_nhien, kich_thuoc)

        def cac_cua_ta():
            return loc_song_phuong(
                anh,
                ban_kinh=ban_kinh,
                khong_gian_sigma=khong_gian_sigma,
                khoang_sigma=khoang_sigma,
            )

        def tham_chieu():
            return cv2.bilateralFilter(
                anh,
                2 * ban_kinh + 1,
                khoang_sigma,
                khong_gian_sigma,
            )

        ms_cua_ta, anh_cua_ta = _goi_trung_vi(cac_cua_ta, lap_lai)
        ms_tham_chieu, anh_tham_chieu = _goi_trung_vi(tham_chieu, lap_lai)
        delta = np.abs(
            anh_cua_ta.astype(np.float64)
            - anh_tham_chieu.astype(np.float64)
        )
        cac_hang.append(
            {
                "size": list(kich_thuoc),
                "radius": ban_kinh,
                "sigma_space": khong_gian_sigma,
                "sigma_range": khoang_sigma,
                "ours_ms": round(ms_cua_ta, 3),
                "opencv_ms": round(ms_tham_chieu, 3),
                "mean_abs_diff": round(float(delta.mean()), 4),
                "max_abs_diff": round(float(delta.max()), 4),
                "peak_mib_ours": round(_mib_dinh(cac_cua_ta), 3),
            }
        )
    return cac_hang


def danh_gia_gamma(bo_sinh_ngau_nhien, cac_kich_thuoc, lap_lai):
    cac_hang = []
    gamma = 1.7
    for kich_thuoc in cac_kich_thuoc:
        anh = _xam_ngau_nhien(bo_sinh_ngau_nhien, kich_thuoc)

        def cac_cua_ta():
            return dung_gamma(anh, gamma=gamma)

        def tham_chieu():
            return np.clip(
                np.rint(
                    (anh.astype(np.float64) / 255.0) ** gamma * 255.0
                ),
                0,
                255,
            ).astype(np.uint8)

        ms_cua_ta, anh_cua_ta = _goi_trung_vi(cac_cua_ta, lap_lai)
        ms_tham_chieu, anh_tham_chieu = _goi_trung_vi(tham_chieu, lap_lai)
        delta = np.abs(
            anh_cua_ta.astype(np.int16) - anh_tham_chieu.astype(np.int16)
        )
        cac_hang.append(
            {
                "size": list(kich_thuoc),
                "gamma": gamma,
                "ours_ms": round(ms_cua_ta, 3),
                "numpy_reference_ms": round(ms_tham_chieu, 3),
                "max_abs_diff": int(delta.max()),
            }
        )
    return cac_hang


def danh_gia_unsharp(bo_sinh_ngau_nhien, cac_kich_thuoc, lap_lai):
    cac_hang = []
    cuong_do = 0.8
    sigma = 1.5
    for kich_thuoc in cac_kich_thuoc:
        anh = _xam_ngau_nhien(bo_sinh_ngau_nhien, kich_thuoc)

        def cac_cua_ta():
            return mat_na_unsharp(anh, cuong_do=cuong_do, sigma=sigma)

        def tham_chieu():
            da_lam_mo = cv2.GaussianBlur(anh, (0, 0), sigmaX=sigma)
            cac_gia_tri = (
                anh.astype(np.float64)
                + cuong_do
                * (anh.astype(np.float64) - da_lam_mo.astype(np.float64))
            )
            return np.clip(np.rint(cac_gia_tri), 0, 255).astype(np.uint8)

        ms_cua_ta, anh_cua_ta = _goi_trung_vi(cac_cua_ta, lap_lai)
        ms_tham_chieu, anh_tham_chieu = _goi_trung_vi(tham_chieu, lap_lai)
        delta = np.abs(
            anh_cua_ta.astype(np.float64)
            - anh_tham_chieu.astype(np.float64)
        )
        cac_hang.append(
            {
                "size": list(kich_thuoc),
                "strength": cuong_do,
                "sigma": sigma,
                "ours_ms": round(ms_cua_ta, 3),
                "opencv_reference_ms": round(ms_tham_chieu, 3),
                "mean_abs_diff": round(float(delta.mean()), 4),
                "max_abs_diff": round(float(delta.max()), 4),
                "peak_mib_ours": round(_mib_dinh(cac_cua_ta), 3),
            }
        )
    return cac_hang


def danh_gia_nhieu(bo_sinh_ngau_nhien, kich_thuoc, lap_lai):
    cac_hang = []
    for dung_sigma in (3.0, 8.0, 15.0, 25.0):
        sach = np.full(kich_thuoc, 140.0)
        anh_nhieu = sach + bo_sinh_ngau_nhien.normal(0.0, dung_sigma, size=kich_thuoc)
        anh = np.clip(np.rint(anh_nhieu), 0, 255).astype(np.uint8)

        def uoc_luong():
            return uoc_luong_nhieu(anh)

        uoc_luong_ms, uoc_luong = _goi_trung_vi(uoc_luong, lap_lai)
        cac_hang.append(
            {
                "size": list(kich_thuoc),
                "sigma_true_levels": dung_sigma,
                "estimate_levels": round(float(uoc_luong), 4),
                "relative_error": round(
                    abs(float(uoc_luong) - dung_sigma) / dung_sigma, 4
                ),
                "estimate_ms": round(uoc_luong_ms, 3),
            }
        )

    buoc_nhay = np.full(kich_thuoc, 100, dtype=np.uint8)
    buoc_nhay[:, kich_thuoc[1] // 2 :] = 190
    cac_hang.append(
        {
            "size": list(kich_thuoc),
            "case": "step_edge_no_noise",
            "estimate_levels": round(float(uoc_luong_nhieu(buoc_nhay)), 4),
            "note": "sparse sharp edges do not dominate MAD; this case can be underestimated",
        }
    )

    co_ket_cau = bo_sinh_ngau_nhien.integers(0, 256, size=kich_thuoc, dtype=np.uint8)
    cac_hang.append(
        {
            "size": list(kich_thuoc),
            "case": "textured_no_noise",
            "estimate_levels": round(float(uoc_luong_nhieu(co_ket_cau)), 4),
            "note": "dense texture leaks into the residual; estimate is biased upward",
        }
    )
    return cac_hang


def dung_bao_cao(lap_lai):
    bo_sinh_ngau_nhien = np.random.default_rng(20261125)
    cac_kich_thuoc_chuan = [(256, 256), (512, 512), (1024, 1024)]
    cac_kich_thuoc_song_phuong = [(64, 64), (128, 128), (256, 256)]
    return {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "repeat": lap_lai,
            "seed": 20261125,
        },
        "conventions": {
            "color": "RGB input; uint8 levels 0-255; float normalized 0-1; HSV H in degrees [0,360), S/V in [0,1]",
            "bilateral": "grayscale; range sigma in 8-bit levels; reflect border; exact sliding-window summation with row chunking",
            "gamma": "forward gamma: normalized output equals normalized input raised to gamma",
            "unsharp": "output = input + strength * (input - Gaussian(input)); threshold in 8-bit levels",
            "noise": "MAD of Gaussian high-pass residual with variance correction; uint8 returns levels, float returns normalized units",
        },
        "results": {
            "color": danh_gia_mau(bo_sinh_ngau_nhien, cac_kich_thuoc_chuan, lap_lai),
            "bilateral": danh_gia_song_phuong(bo_sinh_ngau_nhien, cac_kich_thuoc_song_phuong, lap_lai),
            "gamma": danh_gia_gamma(bo_sinh_ngau_nhien, cac_kich_thuoc_chuan, lap_lai),
            "unsharp": danh_gia_unsharp(bo_sinh_ngau_nhien, cac_kich_thuoc_chuan, lap_lai),
            "noise": danh_gia_nhieu(bo_sinh_ngau_nhien, (256, 256), lap_lai),
        },
        "notes": [
            "OpenCV timings include native optimized code; NumPy timings include Python-level loop overhead in Gaussian and unsharp.",
            "Bilateral benchmark uses smaller images because the exact NumPy implementation is O(H*W*radius^2).",
            "This is Phase 1 evidence only; it does not replace or validate the old project benchmark.",
        ],
    }


def chinh():
    bo_phan_tich = argparse.ArgumentParser(
        description="Chay benchmark that nghiem thu Phase 1 Classical DIP."
    )
    bo_phan_tich.add_argument(
        "--output",
        default="docs/research/phase1_benchmark.json",
        help="Duong dan file JSON ket qua.", dest="dau_ra",
    )
    bo_phan_tich.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="So lan chay de lay median.",
    )
    tham_so = bo_phan_tich.parse_args()

    bao_cao = dung_bao_cao(tham_so.repeat)
    dau_ra = Path(tham_so.dau_ra)
    dau_ra.parent.mkdir(parents=True, exist_ok=True)
    dau_ra.write_text(
        json.dumps(bao_cao, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Da luu benchmark: {dau_ra}")
    for ten, cac_hang in bao_cao["results"].items():
        print(f"{ten}: {len(cac_hang)} cases")


if __name__ == "__main__":
    chinh()
