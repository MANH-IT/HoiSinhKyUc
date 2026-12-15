"""Stable dataset/config fingerprints for checkpoint integrity checks."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from nghien_cuu.huan_luyen.cau_hinh import CauHinhDuLieu, CauHinhHuanLuyen

PHIEN_BAN_DAU_VAN_TAY = 1

_CAC_TRUONG_BIEN_DONG = frozenset({"created_at"})
_CAC_TRUONG_DUONG_DAN = frozenset(
    {
        "root",
        "checkpoint_dir",
        "metadata_filename",
        "generated_dirname",
        "source_filename",
        "clean_filename",
        "degraded_filename",
        "mask_filename",
        "relative_path",
        "source_path",
    }
)
_CAC_TRUONG_TIEN_XU_LY = (
    "profile",
    "operations",
    "seed",
    "width",
    "height",
    "mode",
    "engine_version",
    "pillow_version",
)
_CAC_TRUONG_BAT_BUOC = (
    "dataset_manifest_hash",
    "dataset_version",
    "split_hash",
    "preprocessing_config_hash",
    "data_config_hash",
)


def _bo_goc(gia_tri: Any) -> str:
    van_ban = str(gia_tri or "").replace("\\", "/").strip()
    if len(van_ban) > 1 and van_ban[1] == ":":
        van_ban = van_ban[2:]
    return van_ban.lstrip("/")


def chuan_hoa_duong_dan(gia_tri: Any, thu_muc_goc: Any = None) -> str:
    van_ban = str(gia_tri or "").replace("\\", "/").strip()
    if not van_ban:
        return ""
    if len(van_ban) > 1 and van_ban[1] == ":":
        van_ban = van_ban[2:]
    while "//" in van_ban:
        van_ban = van_ban.replace("//", "/")
    tuyet_doi = van_ban.startswith("/")
    van_ban = van_ban.lstrip("/")
    cac_phan = [phan for phan in van_ban.split("/") if phan and phan != "."]
    for chi_so in range(len(cac_phan) - 1, -1, -1):
        if cac_phan[chi_so] == "generated":
            return "/".join(cac_phan[chi_so + 1 :]) or "."
    van_ban_goc = _bo_goc(thu_muc_goc) if thu_muc_goc is not None else ""
    if tuyet_doi and van_ban_goc and (van_ban == van_ban_goc or van_ban.startswith(van_ban_goc + "/")):
        return van_ban[len(van_ban_goc) :].lstrip("/") or "."
    while van_ban.startswith("./"):
        van_ban = van_ban[2:]
    return van_ban


def _chuan(gia_tri: Any, *, thu_muc_goc: Any = None, khoa: Optional[str] = None) -> Any:
    if isinstance(gia_tri, dict):
        return {
            str(ten): _chuan(phan_tu, thu_muc_goc=thu_muc_goc, khoa=str(ten))
            for ten, phan_tu in sorted(gia_tri.items(), key=lambda cap: str(cap[0]))
            if str(ten) not in _CAC_TRUONG_BIEN_DONG
        }
    if isinstance(gia_tri, (list, tuple)):
        return [_chuan(phan_tu, thu_muc_goc=thu_muc_goc) for phan_tu in gia_tri]
    if isinstance(gia_tri, np.ndarray):
        return _chuan(gia_tri.tolist(), thu_muc_goc=thu_muc_goc, khoa=khoa)
    if isinstance(gia_tri, np.generic):
        return gia_tri.item()
    if isinstance(gia_tri, Path):
        return chuan_hoa_duong_dan(str(gia_tri), thu_muc_goc=thu_muc_goc)
    if isinstance(gia_tri, str) and khoa in _CAC_TRUONG_DUONG_DAN:
        return chuan_hoa_duong_dan(gia_tri, thu_muc_goc=thu_muc_goc)
    return gia_tri


def json_chuan(gia_tri: Any, *, thu_muc_goc: Any = None) -> str:
    return json.dumps(
        _chuan(gia_tri, thu_muc_goc=thu_muc_goc),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def gia_tri_ma_bam(gia_tri: Any, *, thu_muc_goc: Any = None) -> str:
    return hashlib.sha256(json_chuan(gia_tri, thu_muc_goc=thu_muc_goc).encode("utf-8")).hexdigest()


def _ma_bam_cau_hinh_du_lieu(cau_hinh: CauHinhDuLieu) -> str:
    return gia_tri_ma_bam(
        {
            "split": cau_hinh.split,
            "limit": cau_hinh.gioi_han,
            "require_provenance": bool(cau_hinh.yeu_cau_nguon_goc),
            "metadata_filename": chuan_hoa_duong_dan(cau_hinh.ten_tep_sieu_du_lieu),
            "generated_dirname": chuan_hoa_duong_dan(cau_hinh.ten_thu_muc_da_sinh),
            "lq_field": cau_hinh.truong_chat_luong_thap,
            "gt_field": cau_hinh.truong_chuan,
            "mask_field": cau_hinh.truong_mat_na,
        }
    )


def dau_van_tay_bo_du_lieu_cap(cac_hang_tat_ca, cac_hang_da_chon, cau_hinh: CauHinhDuLieu) -> Dict[str, Any]:
    cac_hang = [dict(hang) for hang in cac_hang_tat_ca]
    da_chon = [dict(hang) for hang in cac_hang_da_chon]
    goc_chuan_hoa = Path(cau_hinh.root) / cau_hinh.ten_thu_muc_da_sinh
    return {
        "dataset_kind": "Phase2PairDataset",
        "dataset_manifest_hash": gia_tri_ma_bam(cac_hang, thu_muc_goc=goc_chuan_hoa),
        "dataset_version": gia_tri_ma_bam(da_chon, thu_muc_goc=goc_chuan_hoa),
        "split_hash": gia_tri_ma_bam(
            {
                "split": cau_hinh.split,
                "limit": cau_hinh.gioi_han,
                "sample_ids": [str(hang.get("sample_id", "")) for hang in da_chon],
            }
        ),
        "preprocessing_config_hash": gia_tri_ma_bam(
            [{truong: hang.get(truong) for truong in _CAC_TRUONG_TIEN_XU_LY} for hang in da_chon]
        ),
        "data_config_hash": _ma_bam_cau_hinh_du_lieu(cau_hinh),
        "sample_count": len(da_chon),
        "split": cau_hinh.split,
        "metadata_filename": chuan_hoa_duong_dan(cau_hinh.ten_tep_sieu_du_lieu),
    }


def _ma_bam_mang(gia_tri: Any) -> str:
    mang = np.ascontiguousarray(np.asarray(gia_tri))
    ma_bam = hashlib.sha256()
    ma_bam.update(str(mang.dtype.str).encode("ascii"))
    ma_bam.update(str(mang.shape).encode("ascii"))
    ma_bam.update(mang.tobytes())
    return ma_bam.hexdigest()


def dau_van_tay_bo_du_lieu_tong_quat(bo_du_lieu, cau_hinh: CauHinhDuLieu) -> Dict[str, Any]:
    cac_hang = []
    for chi_so in range(len(bo_du_lieu)):
        phan_tu = bo_du_lieu[chi_so]
        if not isinstance(phan_tu, dict):
            raise ValueError("dataset item phai la dict")
        cac_hang.append(
            {
                "sample_id": str(phan_tu.get("sample_id", chi_so)),
                "source_id": str(phan_tu.get("source_id", "")),
                "lq": _ma_bam_mang(phan_tu.get("lq")),
                "gt": _ma_bam_mang(phan_tu.get("gt")),
                "mask": _ma_bam_mang(phan_tu.get("mask")),
            }
        )
    return {
        "dataset_kind": type(bo_du_lieu).__name__,
        "dataset_manifest_hash": gia_tri_ma_bam(cac_hang),
        "dataset_version": gia_tri_ma_bam(cac_hang),
        "split_hash": gia_tri_ma_bam(
            {
                "split": cau_hinh.split,
                "limit": cau_hinh.gioi_han,
                "sample_ids": [hang["sample_id"] for hang in cac_hang],
            }
        ),
        "preprocessing_config_hash": gia_tri_ma_bam(
            {"dataset_kind": type(bo_du_lieu).__name__, "sample_count": len(cac_hang)}
        ),
        "data_config_hash": _ma_bam_cau_hinh_du_lieu(cau_hinh),
        "sample_count": len(cac_hang),
        "split": cau_hinh.split,
        "metadata_filename": chuan_hoa_duong_dan(cau_hinh.ten_tep_sieu_du_lieu),
    }


def dau_van_tay_bo_du_lieu(bo_du_lieu, cau_hinh: CauHinhDuLieu) -> Dict[str, Any]:
    nguon_cap = getattr(bo_du_lieu, "dau_van_tay", None)
    if callable(nguon_cap):
        ket_qua = dict(nguon_cap())
        if all(truong in ket_qua for truong in _CAC_TRUONG_BAT_BUOC):
            ket_qua.setdefault("dataset_kind", type(bo_du_lieu).__name__)
            ket_qua.setdefault("sample_count", len(bo_du_lieu))
            ket_qua.setdefault("split", cau_hinh.split)
            ket_qua.setdefault("metadata_filename", chuan_hoa_duong_dan(cau_hinh.ten_tep_sieu_du_lieu))
            return ket_qua
    return dau_van_tay_bo_du_lieu_tong_quat(bo_du_lieu, cau_hinh)


def ma_bam_cau_hinh_bo_lay_mau(cau_hinh: CauHinhHuanLuyen, bo_lay_mau: Any = None) -> str:
    return gia_tri_ma_bam(
        {
            "sampler_type": type(bo_lay_mau).__name__ if bo_lay_mau is not None else "BoLayMauManh",
            "patch_size": int(cau_hinh.kich_thuoc_manh),
            "batch_size": int(cau_hinh.kich_thuoc_lo),
            "fixed_patch": bool(cau_hinh.manh_co_dinh),
            "seed": int(cau_hinh.seed),
        }
    )


def dung_dau_van_tay_huan_luyen(
    bo_du_lieu, cau_hinh: CauHinhHuanLuyen, *, bo_lay_mau: Any = None
) -> Dict[str, Any]:
    du_lieu_goi = dau_van_tay_bo_du_lieu(bo_du_lieu, cau_hinh.data)
    du_lieu_goi["sampler_config_hash"] = ma_bam_cau_hinh_bo_lay_mau(cau_hinh, bo_lay_mau=bo_lay_mau)
    return {"format_version": PHIEN_BAN_DAU_VAN_TAY, **du_lieu_goi}
