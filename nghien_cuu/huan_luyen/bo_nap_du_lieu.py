"""Read Phase 2 LQ/GT/mask metadata without touching source photographs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from nghien_cuu.bo_du_lieu.manifest import doc_jsonl
from nghien_cuu.huan_luyen.cau_hinh import CauHinhDuLieu
from nghien_cuu.huan_luyen.dau_van_tay import dau_van_tay_bo_du_lieu_cap


class LoiBoDuLieu(Exception):
    """Raised when a training sample is missing, malformed or unverifiable."""


@dataclass(frozen=True)
class MauHuanLuyen:
    id_mau: str
    id_nguon: str
    license: str
    dong_y: str
    split: str
    duong_dan_chat_luong_thap: Path
    duong_dan_chuan: Path
    duong_dan_mat_na: Optional[Path]


def _tuong_doi_an_toan(gia_tri: Any, truong: str) -> Path:
    van_ban = str(gia_tri or "").strip()
    if not van_ban:
        raise LoiBoDuLieu(f"thieu {truong}")
    duong_dan = Path(van_ban)
    if duong_dan.is_absolute() or ".." in duong_dan.parts:
        raise LoiBoDuLieu(f"{truong} khong duoc la duong dan tuyet doi hoac chua '..'")
    return duong_dan


def _doc_rgb(duong_dan: Path, nhan_ten: str) -> np.ndarray:
    try:
        with Image.open(duong_dan) as anh:
            return np.asarray(anh.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, ValueError) as loi:
        raise LoiBoDuLieu(f"khong doc duoc {nhan_ten}: {duong_dan}") from loi


def _doc_mat_na(duong_dan: Path) -> np.ndarray:
    try:
        with Image.open(duong_dan) as anh:
            du_lieu = np.asarray(anh.convert("L"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, ValueError) as loi:
        raise LoiBoDuLieu(f"khong doc duoc mask: {duong_dan}") from loi
    if not np.isin(du_lieu, (0, 255)).all():
        raise LoiBoDuLieu(f"mask khong nhi phan (0/255): {duong_dan}")
    return du_lieu


class BoDuLieuCap:
    """A validated, immutable view of selected metadata rows."""

    def __init__(
        self,
        cac_mau: List[MauHuanLuyen],
        *,
        cac_hang=None,
        cac_hang_da_chon=None,
        cau_hinh: Optional[CauHinhDuLieu] = None,
    ) -> None:
        self._cac_mau = tuple(cac_mau)
        self._cac_hang = tuple(cac_hang or ())
        self._du_lieu_hang_da_chon = tuple(cac_hang_da_chon or ())
        self._cau_hinh = cau_hinh

    @classmethod
    def from_config(cls, cau_hinh: CauHinhDuLieu) -> "BoDuLieuCap":
        thu_muc_goc = Path(cau_hinh.root)
        duong_dan_sieu_du_lieu = thu_muc_goc / cau_hinh.ten_tep_sieu_du_lieu
        if not duong_dan_sieu_du_lieu.is_file():
            raise LoiBoDuLieu(f"khong tim thay metadata: {duong_dan_sieu_du_lieu}")
        da_chon: List[MauHuanLuyen] = []
        cac_hang_da_chon: List[Dict[str, Any]] = []
        cac_hang_tat_ca = doc_jsonl(duong_dan_sieu_du_lieu)
        for hang in cac_hang_tat_ca:
            if str(hang.get("split", "")) != cau_hinh.split:
                continue
            id_mau = str(hang.get("sample_id", "")).strip()
            if not id_mau:
                raise LoiBoDuLieu("sample_id rong trong metadata")
            ten_giay_phep = str(hang.get("license", "")).strip()
            dong_y = str(hang.get("consent", "")).strip()
            if cau_hinh.yeu_cau_nguon_goc and (not ten_giay_phep or not dong_y):
                raise LoiBoDuLieu(f"sample {id_mau} thieu license hoac consent")
            da_sinh = thu_muc_goc / cau_hinh.ten_thu_muc_da_sinh
            duong_dan_chat_luong_thap = da_sinh / _tuong_doi_an_toan(hang.get(cau_hinh.truong_chat_luong_thap), cau_hinh.truong_chat_luong_thap)
            duong_dan_chuan = da_sinh / _tuong_doi_an_toan(hang.get(cau_hinh.truong_chuan), cau_hinh.truong_chuan)
            gia_tri_mat_na = hang.get(cau_hinh.truong_mat_na)
            duong_dan_mat_na = (
                da_sinh / _tuong_doi_an_toan(gia_tri_mat_na, cau_hinh.truong_mat_na)
                if gia_tri_mat_na
                else None
            )
            for duong_dan in (duong_dan_chat_luong_thap, duong_dan_chuan, duong_dan_mat_na):
                if duong_dan is not None and not duong_dan.is_file():
                    raise LoiBoDuLieu(f"thieu file: {duong_dan}")
            da_chon.append(
                MauHuanLuyen(
                    id_mau=id_mau,
                    id_nguon=str(hang.get("source_id", "unknown")),
                    license=ten_giay_phep,
                    dong_y=dong_y,
                    split=cau_hinh.split,
                    duong_dan_chat_luong_thap=duong_dan_chat_luong_thap,
                    duong_dan_chuan=duong_dan_chuan,
                    duong_dan_mat_na=duong_dan_mat_na,
                )
            )
            cac_hang_da_chon.append(dict(hang))
            if cau_hinh.gioi_han is not None and len(da_chon) >= cau_hinh.gioi_han:
                break
        if not da_chon:
            raise LoiBoDuLieu(f"khong co sample nao cho split={cau_hinh.split}")
        return cls(da_chon, cac_hang=cac_hang_tat_ca, cac_hang_da_chon=cac_hang_da_chon, cau_hinh=cau_hinh)

    def __len__(self) -> int:
        return len(self._cac_mau)

    def __getitem__(self, chi_so: int) -> Dict[str, Any]:
        mau = self._cac_mau[int(chi_so)]
        chat_luong_thap = _doc_rgb(mau.duong_dan_chat_luong_thap, "lq")
        chuan = _doc_rgb(mau.duong_dan_chuan, "gt")
        if chat_luong_thap.shape != chuan.shape:
            raise LoiBoDuLieu(f"LQ va GT khong khop kich thuoc: {mau.id_mau}")
        mat_na = _doc_mat_na(mau.duong_dan_mat_na) if mau.duong_dan_mat_na is not None else np.zeros(chat_luong_thap.shape[:2], np.uint8)
        if mat_na.shape != chat_luong_thap.shape[:2]:
            raise LoiBoDuLieu(f"mask khong khop kich thuoc: {mau.id_mau}")
        return {
            "sample_id": mau.id_mau,
            "source_id": mau.id_nguon,
            "license": mau.license,
            "consent": mau.dong_y,
            "split": mau.split,
            "lq": chat_luong_thap,
            "gt": chuan,
            "mask": mat_na.astype(np.float32) / 255.0,
        }

    def dau_van_tay(self) -> Dict[str, Any]:
        if self._cau_hinh is None:
            return {"dataset_kind": "BoDuLieuCap", "sample_count": len(self._cac_mau)}
        return dau_van_tay_bo_du_lieu_cap(self._cac_hang, self._du_lieu_hang_da_chon, self._cau_hinh)

    def tom_tat(self) -> Dict[str, Any]:
        cac_giay_phep = sorted({mau.license for mau in self._cac_mau})
        cac_dong_y = sorted({mau.dong_y for mau in self._cac_mau})
        return {
            "count": len(self._cac_mau),
            "split": sorted({mau.split for mau in self._cac_mau}),
            "licenses": cac_giay_phep,
            "consents": cac_dong_y,
            "sample_ids": [mau.id_mau for mau in self._cac_mau],
        }
