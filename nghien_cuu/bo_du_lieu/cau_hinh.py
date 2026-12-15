import hashlib
from pathlib import Path

import PIL

PHIEN_BAN_BO_MAY = "phase2.0"
PHIEN_BAN_PILLOW = PIL.__version__

CAC_HAU_TO_ANH = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

CAC_TRUONG_NGUON_BAT_BUOC = (
    "source_id",
    "relative_path",
    "source_path",
    "dataset_source",
    "width",
    "height",
    "mode",
    "format",
    "sha256",
    "bytes",
    "license",
    "consent",
)

CAC_TRUONG_MAU_BAT_BUOC = (
    "sample_id",
    "source_id",
    "dataset_source",
    "source_filename",
    "width",
    "height",
    "mode",
    "seed",
    "profile",
    "operations",
    "clean_filename",
    "degraded_filename",
    "engine_version",
    "pillow_version",
    "created_at",
)

THU_TU_PHEP_TOAN = (
    "fading",
    "blur",
    "resolution",
    "scratches",
    "missing",
    "noise",
    "jpeg",
)

CAC_THU_MUC_LUU_TRU = (
    "source",
    "generated/clean",
    "generated/degraded",
    "generated/masks",
    "generated/inspection",
    "manifests",
    "splits",
    "metadata",
    "reports",
)

CAC_HO_SO = {
    "mild": {
        "noise": {"probability": 0.50, "sigma_range": [2.0, 6.0]},
        "blur": {"probability": 0.40, "sigma_range": [0.4, 1.0]},
        "scratches": {
            "probability": 0.20,
            "count_range": [0, 2],
            "width_range": [1, 1],
            "length_range": [0.02, 0.10],
            "intensity_range": [8.0, 25.0],
        },
        "missing": {
            "probability": 0.15,
            "count_range": [0, 1],
            "area_range": [0.0005, 0.004],
            "irregularity_range": [0.30, 0.60],
            "fill_level_range": [200.0, 255.0],
        },
        "fading": {
            "probability": 0.50,
            "brightness_range": [0.92, 1.05],
            "contrast_range": [0.85, 1.00],
            "gamma_range": [0.95, 1.15],
        },
        "jpeg": {
            "probability": 0.30,
            "quality_range": [85, 95],
            "subsampling_options": [0, 2],
        },
        "resolution": {
            "probability": 0.25,
            "scale_range": [0.80, 0.95],
        },
        "shuffle_non_jpeg": True,
    },
    "moderate": {
        "noise": {"probability": 0.75, "sigma_range": [6.0, 14.0]},
        "blur": {"probability": 0.65, "sigma_range": [1.0, 2.2]},
        "scratches": {
            "probability": 0.45,
            "count_range": [0, 4],
            "width_range": [1, 2],
            "length_range": [0.04, 0.20],
            "intensity_range": [25.0, 60.0],
        },
        "missing": {
            "probability": 0.35,
            "count_range": [0, 2],
            "area_range": [0.002, 0.015],
            "irregularity_range": [0.40, 0.75],
            "fill_level_range": [160.0, 255.0],
        },
        "fading": {
            "probability": 0.75,
            "brightness_range": [0.82, 1.08],
            "contrast_range": [0.65, 0.95],
            "gamma_range": [0.90, 1.35],
        },
        "jpeg": {
            "probability": 0.60,
            "quality_range": [60, 85],
            "subsampling_options": [0, 2],
        },
        "resolution": {
            "probability": 0.50,
            "scale_range": [0.55, 0.80],
        },
        "shuffle_non_jpeg": True,
    },
    "severe": {
        "noise": {"probability": 0.90, "sigma_range": [14.0, 28.0]},
        "blur": {"probability": 0.85, "sigma_range": [2.2, 4.0]},
        "scratches": {
            "probability": 0.75,
            "count_range": [1, 7],
            "width_range": [1, 3],
            "length_range": [0.08, 0.35],
            "intensity_range": [50.0, 100.0],
        },
        "missing": {
            "probability": 0.70,
            "count_range": [1, 4],
            "area_range": [0.010, 0.050],
            "irregularity_range": [0.55, 0.90],
            "fill_level_range": [120.0, 255.0],
        },
        "fading": {
            "probability": 0.90,
            "brightness_range": [0.70, 1.10],
            "contrast_range": [0.40, 0.80],
            "gamma_range": [0.80, 1.60],
        },
        "jpeg": {
            "probability": 0.85,
            "quality_range": [25, 60],
            "subsampling_options": [0, 2],
        },
        "resolution": {
            "probability": 0.80,
            "scale_range": [0.30, 0.55],
        },
        "shuffle_non_jpeg": True,
    },
}


def de_xuat_cac_ti_le_chia(so_luong):
    so_luong = int(so_luong)
    if so_luong < 3:
        raise ValueError("can toi thieu 3 anh nguon de chia train/val/test")
    if so_luong < 10:
        cac_ti_le = {"train": 0.60, "val": 0.20, "test": 0.20}
        ghi_chu = "dataset nho: ty le 60/20/20, ket qua co do bien dong cao"
    elif so_luong < 50:
        cac_ti_le = {"train": 0.70, "val": 0.15, "test": 0.15}
        ghi_chu = "dataset trung binh: ty le 70/15/15"
    else:
        cac_ti_le = {"train": 0.80, "val": 0.10, "test": 0.10}
        ghi_chu = "dataset du lon: ty le 80/10/10"
    return {"ratios": cac_ti_le, "note": ghi_chu}


def xac_thuc_ho_so(ho_so):
    if not isinstance(ho_so, dict):
        raise ValueError("profile phai la dict")
    for ten in THU_TU_PHEP_TOAN:
        if ten not in ho_so:
            raise ValueError(f"profile thieu operation: {ten}")
        cau_hinh = ho_so[ten]
        xac_suat = float(cau_hinh.get("probability", -1.0))
        if not 0.0 <= xac_suat <= 1.0:
            raise ValueError(f"xac suat cua {ten} khong hop le")
        for khoa, gia_tri in cau_hinh.items():
            if khoa.endswith("_range"):
                if not isinstance(gia_tri, (list, tuple)) or len(gia_tri) != 2:
                    raise ValueError(f"{ten}.{khoa} phai co 2 phan tu")
                if float(gia_tri[0]) > float(gia_tri[1]):
                    raise ValueError(f"{ten}.{khoa} giam dan")
    return ho_so


def tao_luu_tru(thu_muc_goc):
    thu_muc_goc = Path(thu_muc_goc)
    for tuong_doi in CAC_THU_MUC_LUU_TRU:
        (thu_muc_goc / tuong_doi).mkdir(parents=True, exist_ok=True)
    return thu_muc_goc


def suy_ra_hat_giong(hat_giong_co_so, phep_toan, chi_so=0):
    du_lieu_goi = f"{int(hat_giong_co_so)}:{phep_toan}:{int(chi_so)}".encode("utf-8")
    ma_bam = hashlib.sha256(du_lieu_goi).digest()
    return int.from_bytes(ma_bam[:8], byteorder="big")
