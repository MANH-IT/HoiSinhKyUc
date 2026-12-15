"""Small JSON checkpoint format for the NumPy training engine."""

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from nghien_cuu.bo_du_lieu.manifest import bay_gio_utc
from nghien_cuu.huan_luyen.cau_hinh import CauHinhHuanLuyen

DINH_DANG_DIEM_LUU = "hkr-phase4-checkpoint"
PHIEN_BAN_DIEM_LUU = 1
PHIEN_BAN_DINH_DANG_TOAN_VEN = 1
CAC_CHINH_SACH_TOAN_VEN = ("strict", "warn", "legacy", "ignore")


class LoiDiemLuu(ValueError):
    """Raised for missing or incompatible checkpoint data."""


class LoiToanVenDiemLuu(LoiDiemLuu):
    """Raised when checkpoint dataset/config identity cannot be trusted."""

    def __init__(self, ly_do: str, thong_bao: str) -> None:
        self.ly_do = ly_do
        super().__init__(thong_bao)


def _xac_thuc_chinh_sach_toan_ven(chinh_sach: str) -> str:
    if chinh_sach not in CAC_CHINH_SACH_TOAN_VEN:
        raise LoiDiemLuu(
            "integrity_policy khong hop le: "
            + str(chinh_sach)
            + " (hop le: "
            + ", ".join(CAC_CHINH_SACH_TOAN_VEN)
            + ")"
        )
    return chinh_sach


def _kiem_tra_toan_ven(du_lieu_goi: Dict[str, Any], ky_vong: Optional[Dict[str, Any]], chinh_sach: str):
    if ky_vong is None or chinh_sach == "ignore":
        return "ignored" if chinh_sach == "ignore" and ky_vong is not None else "not_checked"

    thuc_te = du_lieu_goi.get("integrity")
    if not isinstance(thuc_te, dict):
        ly_do = "missing"
        chi_tiet = "checkpoint khong co dataset fingerprint"
    elif thuc_te.get("format_version") != PHIEN_BAN_DINH_DANG_TOAN_VEN:
        ly_do = "version"
        chi_tiet = "phien ban fingerprint khong tuong thich"
    elif thuc_te != ky_vong:
        ly_do = "mismatch"
        khac_nhau = sorted(
            khoa
            for khoa in set(thuc_te) | set(ky_vong)
            if thuc_te.get(khoa) != ky_vong.get(khoa)
        )
        chi_tiet = "dataset/config khong khop: " + ", ".join(khac_nhau)
    else:
        return "ok"

    if chinh_sach == "warn" or (chinh_sach == "legacy" and ly_do == "missing"):
        warnings.warn(
            "CHECKPOINT_INTEGRITY_" + ly_do.upper() + ": " + chi_tiet,
            RuntimeWarning,
            stacklevel=4,
        )
        return ly_do
    raise LoiToanVenDiemLuu(ly_do, chi_tiet)


def luu_diem_luu(
    duong_dan,
    *,
    mo_hinh,
    bo_toi_uu,
    cau_hinh: CauHinhHuanLuyen,
    ky: int,
    buoc_nhay: int,
    lich_su: Sequence[Dict[str, Any]],
    trang_thai_bo_sinh_ngau_nhien: Optional[Dict[str, Any]] = None,
    sieu_du_lieu: Optional[Dict[str, Any]] = None,
    toan_ven: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write one atomic, JSON-serialisable checkpoint."""

    dich = Path(duong_dan)
    dich.parent.mkdir(parents=True, exist_ok=True)
    cac_tham_so = []
    for chi_so, tham_so_don in enumerate(mo_hinh.parameters()):
        du_lieu = np.asarray(tham_so_don.data, dtype=np.float32)
        if not np.isfinite(du_lieu).all():
            raise LoiDiemLuu(f"parameter[{chi_so}] chua NaN hoac Inf")
        cac_tham_so.append(
            {
                "index": chi_so,
                "shape": list(du_lieu.shape),
                "data": du_lieu.tolist(),
            }
        )
    du_lieu_goi = {
        "format": DINH_DANG_DIEM_LUU,
        "version": PHIEN_BAN_DIEM_LUU,
        "created_at": bay_gio_utc(),
        "config": cau_hinh.to_dict(),
        "model_config": mo_hinh.config.to_dict(),
        "epoch": int(ky),
        "step": int(buoc_nhay),
        "parameters": cac_tham_so,
        "optimizer": bo_toi_uu.state_dict(),
        "rng_state": trang_thai_bo_sinh_ngau_nhien,
        "history": list(lich_su),
        "metadata": dict(sieu_du_lieu or {}),
        "integrity": dict(toan_ven) if toan_ven is not None else None,
    }
    tam_thoi = dich.with_name(dich.name + ".tmp")
    tam_thoi.write_text(
        json.dumps(du_lieu_goi, ensure_ascii=False, indent=None) + "\n",
        encoding="utf-8",
    )
    os.replace(tam_thoi, dich)
    return dich


def tai_diem_luu(
    duong_dan,
    *,
    mo_hinh,
    bo_toi_uu=None,
    toan_ven_ky_vong: Optional[Dict[str, Any]] = None,
    chinh_sach_toan_ven: str = "strict",
):
    """Validate integrity, then restore model/optimizer state."""
    chinh_sach_toan_ven = _xac_thuc_chinh_sach_toan_ven(chinh_sach_toan_ven)

    nguon = Path(duong_dan)
    if not nguon.is_file():
        raise LoiDiemLuu(f"khong tim thay checkpoint: {nguon}")
    try:
        du_lieu_goi = json.loads(nguon.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as loi:
        raise LoiDiemLuu(f"checkpoint hong: {nguon}") from loi
    if not isinstance(du_lieu_goi, dict):
        raise LoiDiemLuu("checkpoint phai la dict")
    if du_lieu_goi.get("format") != DINH_DANG_DIEM_LUU:
        raise LoiDiemLuu("dinh dang checkpoint khong hop le")
    if du_lieu_goi.get("version") != PHIEN_BAN_DIEM_LUU:
        raise LoiDiemLuu("phien ban checkpoint khong tuong thich")
    trang_thai_toan_ven = _kiem_tra_toan_ven(du_lieu_goi, toan_ven_ky_vong, chinh_sach_toan_ven)
    if du_lieu_goi.get("model_config") != mo_hinh.config.to_dict():
        raise LoiDiemLuu("model_config khong khop")
    try:
        cau_hinh = CauHinhHuanLuyen.from_dict(du_lieu_goi.get("config", {}))
    except (TypeError, ValueError) as loi:
        raise LoiDiemLuu("config checkpoint khong hop le") from loi

    cac_tham_so = du_lieu_goi.get("parameters")
    cac_tham_so_mo_hinh = mo_hinh.parameters()
    if not isinstance(cac_tham_so, list) or len(cac_tham_so) != len(cac_tham_so_mo_hinh):
        raise LoiDiemLuu("so luong parameter khong khop")
    for chi_so, (ban_ghi, tham_so_don) in enumerate(zip(cac_tham_so, cac_tham_so_mo_hinh)):
        if not isinstance(ban_ghi, dict) or ban_ghi.get("index") != chi_so:
            raise LoiDiemLuu(f"chi so parameter khong hop le: {chi_so}")
        hinh_dang = tuple(ban_ghi.get("shape", ()))
        if hinh_dang != tuple(tham_so_don.shape):
            raise LoiDiemLuu(f"shape parameter khong khop: {chi_so}")
        try:
            cac_gia_tri = np.asarray(ban_ghi.get("data"), dtype=np.float32).reshape(hinh_dang)
        except (TypeError, ValueError) as loi:
            raise LoiDiemLuu(f"du lieu parameter hong: {chi_so}") from loi
        if not np.isfinite(cac_gia_tri).all():
            raise LoiDiemLuu(f"parameter chua NaN hoac Inf: {chi_so}")
        tham_so_don.data[...] = cac_gia_tri

    if bo_toi_uu is not None:
        try:
            bo_toi_uu.load_state_dict(du_lieu_goi.get("optimizer", {}))
        except (TypeError, ValueError) as loi:
            raise LoiDiemLuu("optimizer state khong hop le") from loi

    lich_su = du_lieu_goi.get("history", [])
    if not isinstance(lich_su, list):
        raise LoiDiemLuu("history khong hop le")
    sieu_du_lieu = du_lieu_goi.get("metadata", {})
    if not isinstance(sieu_du_lieu, dict):
        raise LoiDiemLuu("metadata khong hop le")
    try:
        ky = int(du_lieu_goi.get("epoch", 0))
        buoc_nhay = int(du_lieu_goi.get("step", 0))
    except (TypeError, ValueError) as loi:
        raise LoiDiemLuu("epoch/step khong hop le") from loi
    if ky < 0 or buoc_nhay < 0:
        raise LoiDiemLuu("epoch/step khong duoc am")
    return {
        "epoch": ky,
        "step": buoc_nhay,
        "history": lich_su,
        "config": cau_hinh,
        "rng_state": du_lieu_goi.get("rng_state"),
        "metadata": sieu_du_lieu,
        "created_at": du_lieu_goi.get("created_at", ""),
        "integrity": du_lieu_goi.get("integrity"),
        "integrity_status": trang_thai_toan_ven,
    }


def phuc_che_bo_sinh_ngau_nhien(bo_sinh_ngau_nhien, trang_thai: Optional[Dict[str, Any]]):
    """Restore a ``np.random.Generator`` from checkpoint state."""

    if trang_thai is None:
        return bo_sinh_ngau_nhien
    try:
        bo_sinh_ngau_nhien.bit_generator.state = trang_thai
    except (TypeError, ValueError, KeyError) as loi:
        raise LoiDiemLuu("rng_state khong hop le") from loi
    return bo_sinh_ngau_nhien


def diem_luu_moi_nhat(thu_muc, tien_to: str = "checkpoint-") -> Optional[Path]:
    """Return the highest-numbered ``checkpoint-<step>.json`` file."""

    thu_muc_goc = Path(thu_muc)
    if not thu_muc_goc.is_dir():
        return None
    cac_ung_vien = []
    for duong_dan in thu_muc_goc.glob(f"{tien_to}*.json"):
        hau_to = duong_dan.name[len(tien_to) : -5]
        if hau_to.isdigit():
            cac_ung_vien.append((int(hau_to), duong_dan))
    return max(cac_ung_vien)[1] if cac_ung_vien else None
