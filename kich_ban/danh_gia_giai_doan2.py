import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

import numpy as np
import PIL
from PIL import Image

from nghien_cuu.bo_du_lieu import suy_giam as deg
from nghien_cuu.bo_du_lieu.cau_hinh import PHIEN_BAN_BO_MAY, CAC_HO_SO
from nghien_cuu.bo_du_lieu.nap import dung_manifest_nguon, tai_anh
from nghien_cuu.bo_du_lieu.manifest import ghi_json
from nghien_cuu.bo_du_lieu.quy_trinh import (
    ghep_suy_giam,
    sinh_bo_du_lieu,
    sinh_cap,
    cac_phep_toan_mau,
)
from nghien_cuu.bo_du_lieu.chia import chia_cac_nguon, ghi_cac_chia
from nghien_cuu.bo_du_lieu.kiem_dinh import xac_thuc_bo_du_lieu
from nghien_cuu.bo_du_lieu.phan_tich import ghi_phan_tich


def _goi_trung_vi(ham, lap_lai):
    cac_thoi_luong = []
    ket_qua = None
    for _ in range(lap_lai):
        da_bat_dau = time.perf_counter()
        ket_qua = ham()
        cac_thoi_luong.append((time.perf_counter() - da_bat_dau) * 1000.0)
    return statistics.median(cac_thoi_luong), ket_qua


def _tao_cac_nguon(thu_muc, so_luong, kich_thuoc):
    thu_muc.mkdir(parents=True, exist_ok=True)
    bo_sinh_ngau_nhien = np.random.default_rng(20261125)
    for chi_so in range(so_luong):
        co_so = np.linspace(0, 255, kich_thuoc[1], dtype=np.float64)
        gradient = np.tile(co_so, (kich_thuoc[0], 1))
        nhieu = bo_sinh_ngau_nhien.normal(0.0, 12.0, size=kich_thuoc)
        mang = np.clip(np.rint(gradient + nhieu), 0, 255).astype(np.uint8)
        if chi_so % 2 == 0:
            mang = np.stack((mang, mang[::-1], mang[:, ::-1]), axis=2)
        Image.fromarray(mang).save(thu_muc / f"synthetic_{chi_so:02d}.png")


def _danh_gia_cac_phep_toan(anh, lap_lai):
    cac_phep_toan = {
        "gaussian_noise": lambda: deg.them_nhieu_gauss(anh, sigma=8.0, hat_giong=1),
        "gaussian_blur": lambda: deg.suy_giam_lam_mo_gauss(anh, sigma=1.5),
        "scratches": lambda: deg.them_cac_vet_xuoc(
            anh,
            so_luong=3,
            khoang_chieu_rong=(1, 2),
            khoang_do_dai=(0.04, 0.20),
            khoang_cuong_do=(25.0, 60.0),
            hat_giong=2,
        ),
        "missing_mask": lambda: deg.tao_mat_na_thieu(
            anh,
            so_luong=2,
            khoang_dien_tich=(0.002, 0.015),
            khoang_do_bat_thuong=(0.4, 0.75),
            hat_giong=3,
        ),
        "fading": lambda: deg.ap_dung_phai_mau(
            anh,
            do_sang=0.9,
            tuong_phan=0.8,
            gamma=1.2,
        ),
        "jpeg": lambda: deg.nen_du_lieu_jpeg(anh, chat_luong=55, lay_mau_con=2),
        "resolution": lambda: deg.suy_giam_do_phan_giai(
            anh,
            ti_le=0.6,
            loc_xuong="BILINEAR",
            loc_phong_len="BICUBIC",
        ),
    }
    cac_hang = []
    for ten, ham in cac_phep_toan.items():
        thoi_luong, ket_qua = _goi_trung_vi(ham, lap_lai)
        cac_hang.append(
            {
                "operation": ten,
                "median_ms": round(thoi_luong, 4),
                "result_shape": list(np.asarray(ket_qua[0] if isinstance(ket_qua, tuple) else ket_qua).shape),
            }
        )

    da_lay_mau = cac_phep_toan_mau(CAC_HO_SO["moderate"], hat_giong=99)
    ms_da_ghep, da_ghep = _goi_trung_vi(
        lambda: ghep_suy_giam(anh, da_lay_mau),
        lap_lai,
    )
    cac_hang.append(
        {
            "operation": "composed_moderate",
            "median_ms": round(ms_da_ghep, 4),
            "result_shape": list(da_ghep[0].shape),
            "sampled_operations": [phep["name"] for phep in da_lay_mau],
        }
    )
    return cac_hang


def dung_bao_cao(lap_lai):
    with tempfile.TemporaryDirectory() as tam_thoi:
        thu_muc_goc = Path(tam_thoi)
        thu_muc_nguon = thu_muc_goc / "source"
        goc_dau_ra = thu_muc_goc / "out"
        _tao_cac_nguon(thu_muc_nguon, so_luong=12, kich_thuoc=(128, 128))

        nap_ms, (manifest, nap_bao_cao, _, _) = _goi_trung_vi(
            lambda: dung_manifest_nguon(
                thu_muc_nguon,
                goc_dau_ra,
                nguon_bo_du_lieu="benchmark-synthetic",
                ten_giay_phep="synthetic",
                dong_y="generated",
            ),
            lap_lai,
        )
        chia_ms, (cac_chia, chia_sieu_du_lieu) = _goi_trung_vi(
            lambda: chia_cac_nguon(manifest["sources"], hat_giong=7),
            lap_lai,
        )
        ghi_cac_chia(goc_dau_ra, cac_chia, chia_sieu_du_lieu)

        nguon = manifest["sources"][0]
        anh = tai_anh(nguon["source_path"])["array"]
        cac_hang_phep_toan = _danh_gia_cac_phep_toan(anh, lap_lai)

        ms_cap, cap = _goi_trung_vi(
            lambda: sinh_cap(
                nguon,
                goc_dau_ra,
                ten_ho_so="moderate",
                ho_so=CAC_HO_SO["moderate"],
                hat_giong=123,
                chia="train",
            ),
            lap_lai,
        )
        ms_bo_du_lieu, cac_hang = _goi_trung_vi(
            lambda: sinh_bo_du_lieu(
                manifest,
                goc_dau_ra,
                cac_chia,
                ten_ho_so="moderate",
                hat_giong=7,
                chia="train",
                gioi_han=4,
            ),
            lap_lai,
        )
        ms_kiem_dinh, kiem_dinh = _goi_trung_vi(
            lambda: xac_thuc_bo_du_lieu(goc_dau_ra),
            lap_lai,
        )
        ms_phan_tich, phan_tich = _goi_trung_vi(
            lambda: ghi_phan_tich(goc_dau_ra),
            lap_lai,
        )

        tracemalloc.start()
        sinh_cap(
            nguon,
            goc_dau_ra,
            ten_ho_so="severe",
            ho_so=CAC_HO_SO["severe"],
            hat_giong=321,
            chia="train",
        )
        _, dinh = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return {
        "scope": "Phase 2 benchmark on synthetic images generated inside a temporary directory; not real historical data",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "engine_version": PHIEN_BAN_BO_MAY,
            "repeat": lap_lai,
            "source_count": nap_bao_cao["valid"],
            "image_size": [128, 128],
            "seed": 20261125,
        },
        "results": {
            "ingest_ms": round(nap_ms, 4),
            "split_ms": round(chia_ms, 4),
            "operations": cac_hang_phep_toan,
            "single_pair_ms": round(ms_cap, 4),
            "dataset_4_pairs_ms": round(ms_bo_du_lieu, 4),
            "validation_ms": round(ms_kiem_dinh, 4),
            "analysis_ms": round(ms_phan_tich, 4),
            "generate_pair_peak_mib": round(dinh / (1024.0 * 1024.0), 4),
        },
        "checks": {
            "validation_ok": bool(kiem_dinh["ok"]),
            "validation_errors": kiem_dinh["errors"][:10],
            "generated_pairs": int(phan_tich["counts"]["generated_pairs"]),
            "sample_operations": [phep["name"] for phep in cap["operations"]],
            "split_counts": chia_sieu_du_lieu["counts"],
        },
        "notes": [
            "No dataset was downloaded and no source image was modified.",
            "Timings are CPU-only medians over repeated calls in one temporary run.",
            "Synthetic degradation statistics do not describe real archival photographs.",
        ],
    }


def chinh():
    bo_phan_tich = argparse.ArgumentParser(description="Chay benchmark that nghiem thu Phase 2.")
    bo_phan_tich.add_argument(
        "--output",
        default="docs/research/phase2_benchmark.json", dest="dau_ra",
    )
    bo_phan_tich.add_argument("--repeat", type=int, default=3)
    tham_so = bo_phan_tich.parse_args()

    bao_cao = dung_bao_cao(tham_so.repeat)
    dau_ra = Path(tham_so.dau_ra)
    dau_ra.parent.mkdir(parents=True, exist_ok=True)
    dau_ra.write_text(
        json.dumps(bao_cao, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Da luu benchmark: {dau_ra}")
    print(f"Validation: {bao_cao['checks']['validation_ok']}")
    print(f"Operations: {len(bao_cao['results']['operations'])}")


if __name__ == "__main__":
    chinh()
