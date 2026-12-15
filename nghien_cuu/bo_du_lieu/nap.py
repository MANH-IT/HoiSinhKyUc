import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.cau_hinh import (
    PHIEN_BAN_BO_MAY,
    CAC_HAU_TO_ANH,
    tao_luu_tru,
)
from nghien_cuu.bo_du_lieu.manifest import ghi_json


def tep_sha256(duong_dan):
    ma_bam = hashlib.sha256()
    with open(duong_dan, "rb") as xu_ly:
        for manh in iter(lambda: xu_ly.read(1024 * 1024), b""):
            ma_bam.update(manh)
    return ma_bam.hexdigest()


def tai_anh(duong_dan, *, kich_thuoc_toi_thieu=16, kich_thuoc_toi_da=4096):
    duong_dan = Path(duong_dan)
    if not duong_dan.is_file():
        raise FileNotFoundError(f"khong tim thay file: {duong_dan}")
    if duong_dan.stat().st_size == 0:
        raise ValueError("file rong")
    if duong_dan.suffix.lower() not in CAC_HAU_TO_ANH:
        raise ValueError("dinh dang khong duoc ho tro")

    try:
        with Image.open(duong_dan) as do_tham:
            do_tham.verify()
    except Exception as loi:
        raise ValueError(f"anh bi loi: {loi}") from loi

    with Image.open(duong_dan) as anh:
        che_do_goc = anh.mode
        dinh_dang_anh = anh.format
        chieu_rong, chieu_cao = anh.size
        if chieu_rong < kich_thuoc_toi_thieu or chieu_cao < kich_thuoc_toi_thieu:
            raise ValueError("kich thuoc anh nho hon nguong")
        if chieu_rong > kich_thuoc_toi_da or chieu_cao > kich_thuoc_toi_da:
            raise ValueError("kich thuoc anh lon hon nguong")
        che_do = "L" if che_do_goc == "L" else "RGB"
        da_chuyen = anh.convert(che_do)
        mang = np.asarray(da_chuyen)

    if mang.dtype != np.uint8:
        raise TypeError("anh doc ra khong phai uint8")
    if mang.ndim not in (2, 3):
        raise ValueError("anh doc ra co so chieu khong hop le")

    return {
        "array": mang,
        "mode": che_do,
        "original_mode": che_do_goc,
        "format": dinh_dang_anh,
        "width": int(chieu_rong),
        "height": int(chieu_cao),
        "dtype": str(mang.dtype),
    }


def cac_nguon_quet(
    thu_muc,
    *,
    nguon_bo_du_lieu="user-provided",
    ten_giay_phep="unknown",
    dong_y="unknown",
    de_quy=True,
    kich_thuoc_toi_thieu=16,
    kich_thuoc_toi_da=4096,
):
    thu_muc_goc = Path(thu_muc)
    if not thu_muc_goc.is_dir():
        raise ValueError("thu muc nguon khong ton tai")
    cac_duong_dan = (
        sorted(duong_dan for duong_dan in thu_muc_goc.rglob("*") if duong_dan.is_file())
        if de_quy
        else sorted(duong_dan for duong_dan in thu_muc_goc.glob("*") if duong_dan.is_file())
    )
    cac_duong_dan = [
        duong_dan for duong_dan in cac_duong_dan if duong_dan.suffix.lower() in CAC_HAU_TO_ANH
    ]
    cac_so_luong_ten = Counter(duong_dan.name for duong_dan in cac_duong_dan)
    cac_ma_bam_da_thay = {}
    ids_da_dung = set()
    cac_muc = []

    for duong_dan in cac_duong_dan:
        tuong_doi = duong_dan.relative_to(thu_muc_goc).as_posix()
        muc = {
            "relative_path": tuong_doi,
            "source_path": str(duong_dan),
            "dataset_source": nguon_bo_du_lieu,
            "license": ten_giay_phep,
            "consent": dong_y,
            "bytes": duong_dan.stat().st_size,
            "issues": [],
            "valid": False,
        }

        try:
            da_tai = tai_anh(
                duong_dan,
                kich_thuoc_toi_thieu=kich_thuoc_toi_thieu,
                kich_thuoc_toi_da=kich_thuoc_toi_da,
            )
            muc.update(
                {
                    "width": da_tai["width"],
                    "height": da_tai["height"],
                    "mode": da_tai["mode"],
                    "original_mode": da_tai["original_mode"],
                    "format": da_tai["format"],
                    "dtype": da_tai["dtype"],
                }
            )
            ma_bam = tep_sha256(duong_dan)
            muc["sha256"] = ma_bam
            id_nguon = Path(tuong_doi).with_suffix("").as_posix()
            if id_nguon in ids_da_dung:
                muc["issues"].append("source_id_collision")
                id_nguon = f"{id_nguon}_{ma_bam[:8]}"
            ids_da_dung.add(id_nguon)
            muc["source_id"] = id_nguon

            if ma_bam in cac_ma_bam_da_thay:
                muc["issues"].append(f"duplicate_of:{cac_ma_bam_da_thay[ma_bam]}")
            else:
                cac_ma_bam_da_thay[ma_bam] = id_nguon
            if cac_so_luong_ten[duong_dan.name] > 1:
                muc["issues"].append("filename_collision")
            if ten_giay_phep == "unknown" or dong_y == "unknown":
                muc["issues"].append("provenance_unknown")
            muc["valid"] = True
        except (ValueError, TypeError, OSError) as loi:
            muc["issues"].append(f"invalid:{loi}")
            muc["source_id"] = Path(tuong_doi).with_suffix("").as_posix()

        cac_muc.append(muc)

    bao_cao = {
        "root": str(thu_muc_goc),
        "found": len(cac_muc),
        "valid": sum(1 for muc in cac_muc if muc["valid"]),
        "empty_or_corrupt": sum(
            1
            for muc in cac_muc
            if any(van_de.startswith("invalid:") for van_de in muc["issues"])
        ),
        "duplicates": sum(
            1
            for muc in cac_muc
            if any(van_de.startswith("duplicate_of:") for van_de in muc["issues"])
        ),
        "filename_collisions": sum(
            1
            for muc in cac_muc
            if "filename_collision" in muc["issues"]
        ),
        "provenance_unknown": sum(
            1
            for muc in cac_muc
            if "provenance_unknown" in muc["issues"]
        ),
        "entries": cac_muc,
    }
    return cac_muc, bao_cao


def dung_manifest_nguon(
    thu_muc,
    goc_dau_ra,
    *,
    nguon_bo_du_lieu="user-provided",
    ten_giay_phep="unknown",
    dong_y="unknown",
    de_quy=True,
    kich_thuoc_toi_thieu=16,
    kich_thuoc_toi_da=4096,
):
    thu_muc_goc = tao_luu_tru(goc_dau_ra)
    cac_muc, bao_cao = cac_nguon_quet(
        thu_muc,
        nguon_bo_du_lieu=nguon_bo_du_lieu,
        ten_giay_phep=ten_giay_phep,
        dong_y=dong_y,
        de_quy=de_quy,
        kich_thuoc_toi_thieu=kich_thuoc_toi_thieu,
        kich_thuoc_toi_da=kich_thuoc_toi_da,
    )
    cac_muc_hop_le = [muc for muc in cac_muc if muc["valid"]]
    manifest = {
        "engine_version": PHIEN_BAN_BO_MAY,
        "dataset_source": nguon_bo_du_lieu,
        "license": ten_giay_phep,
        "consent": dong_y,
        "source_root": str(Path(thu_muc).resolve()),
        "source_count": len(cac_muc_hop_le),
        "sources": cac_muc_hop_le,
    }
    duong_dan_manifest = ghi_json(thu_muc_goc / "manifests" / "source_manifest.json", manifest)
    duong_dan_bao_cao = ghi_json(thu_muc_goc / "reports" / "ingest_report.json", bao_cao)
    return manifest, bao_cao, duong_dan_manifest, duong_dan_bao_cao
