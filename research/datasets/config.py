import hashlib
from pathlib import Path

import PIL

ENGINE_VERSION = "phase2.0"
PILLOW_VERSION = PIL.__version__

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

REQUIRED_SOURCE_FIELDS = (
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

REQUIRED_SAMPLE_FIELDS = (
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

OPERATION_ORDER = (
    "fading",
    "blur",
    "resolution",
    "scratches",
    "missing",
    "noise",
    "jpeg",
)

STORAGE_DIRS = (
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

PROFILES = {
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


def propose_split_ratios(count):
    count = int(count)
    if count < 3:
        raise ValueError("can toi thieu 3 anh nguon de chia train/val/test")
    if count < 10:
        ratios = {"train": 0.60, "val": 0.20, "test": 0.20}
        note = "dataset nho: ty le 60/20/20, ket qua co do bien dong cao"
    elif count < 50:
        ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
        note = "dataset trung binh: ty le 70/15/15"
    else:
        ratios = {"train": 0.80, "val": 0.10, "test": 0.10}
        note = "dataset du lon: ty le 80/10/10"
    return {"ratios": ratios, "note": note}


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError("profile phai la dict")
    for name in OPERATION_ORDER:
        if name not in profile:
            raise ValueError(f"profile thieu operation: {name}")
        config = profile[name]
        probability = float(config.get("probability", -1.0))
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"xac suat cua {name} khong hop le")
        for key, value in config.items():
            if key.endswith("_range"):
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ValueError(f"{name}.{key} phai co 2 phan tu")
                if float(value[0]) > float(value[1]):
                    raise ValueError(f"{name}.{key} giam dan")
    return profile


def make_storage(root):
    root = Path(root)
    for relative in STORAGE_DIRS:
        (root / relative).mkdir(parents=True, exist_ok=True)
    return root


def derive_seed(base_seed, operation, index=0):
    payload = f"{int(base_seed)}:{operation}:{int(index)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big")
