from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.cau_hinh import (
    THU_TU_PHEP_TOAN,
    CAC_HO_SO,
    CAC_TRUONG_MAU_BAT_BUOC,
    CAC_TRUONG_NGUON_BAT_BUOC,
    suy_ra_hat_giong,
)
from nghien_cuu.bo_du_lieu.manifest import doc_json, doc_jsonl
from nghien_cuu.bo_du_lieu.chia import chia_chi_so


def _bao_cao():
    return {"ok": True, "errors": [], "warnings": [], "checks": {}}


def _loi(bao_cao, thong_bao):
    bao_cao["errors"].append(thong_bao)
    bao_cao["ok"] = False


def _canh_bao(bao_cao, thong_bao):
    bao_cao["warnings"].append(thong_bao)


def _tai_mang(duong_dan):
    with Image.open(duong_dan) as anh:
        che_do = anh.mode
        mang = np.asarray(anh.convert("RGB" if che_do not in ("L", "RGB") else che_do))
    return mang, che_do


def xac_thuc_manifest_nguon(manifest):
    bao_cao = _bao_cao()
    cac_nguon = manifest.get("sources", [])
    ids_da_thay = set()
    cac_duong_dan_da_thay = set()

    for chi_so, nguon in enumerate(cac_nguon):
        for truong in CAC_TRUONG_NGUON_BAT_BUOC:
            if truong not in nguon:
                _loi(bao_cao, f"source[{chi_so}] thieu {truong}")
        id_nguon = nguon.get("source_id")
        if id_nguon in ids_da_thay:
            _loi(bao_cao, f"source_id trung: {id_nguon}")
        ids_da_thay.add(id_nguon)
        duong_dan = nguon.get("source_path")
        if duong_dan in cac_duong_dan_da_thay:
            _loi(bao_cao, f"source_path trung: {duong_dan}")
        cac_duong_dan_da_thay.add(duong_dan)
        if duong_dan and not Path(duong_dan).is_file():
            _loi(bao_cao, f"khong tim thay anh nguon: {duong_dan}")
        if nguon.get("license") == "unknown" or nguon.get("consent") == "unknown":
            _canh_bao(bao_cao, f"provenance chua ro: {id_nguon}")

    bao_cao["checks"]["source_count"] = len(cac_nguon)
    return bao_cao


def xac_thuc_sieu_du_lieu(cac_hang):
    bao_cao = _bao_cao()
    ids_da_thay = set()

    for chi_so, hang in enumerate(cac_hang):
        for truong in CAC_TRUONG_MAU_BAT_BUOC:
            if truong not in hang:
                _loi(bao_cao, f"sample[{chi_so}] thieu {truong}")
        id_mau = hang.get("sample_id")
        if id_mau in ids_da_thay:
            _loi(bao_cao, f"sample_id trung: {id_mau}")
        ids_da_thay.add(id_mau)

        hat_giong = hang.get("seed")
        if not isinstance(hat_giong, int):
            _loi(bao_cao, f"sample[{id_mau}] seed khong hop le")
        else:
            for phep in hang.get("operations", []):
                ky_vong = suy_ra_hat_giong(hat_giong, phep.get("name"), phep.get("seed_index", 0))
                if int(phep.get("seed", -1)) != ky_vong:
                    _loi(
                        bao_cao,
                        f"sample[{id_mau}] seed operation khong khop: {phep.get('name')}",
                    )

        ho_so = CAC_HO_SO.get(hang.get("profile"))
        if ho_so is None:
            _loi(bao_cao, f"sample[{id_mau}] profile khong ton tai")
            continue
        for phep in hang.get("operations", []):
            ten = phep.get("name")
            if ten not in THU_TU_PHEP_TOAN:
                _loi(bao_cao, f"sample[{id_mau}] operation la: {ten}")
                continue
            cac_tham_so = phep.get("params", {})
            for khoa, gia_tri in cac_tham_so.items():
                khoa_khoang = f"{khoa}_range"
                if khoa_khoang in ho_so[ten] and isinstance(gia_tri, (int, float)):
                    thap, cao = ho_so[ten][khoa_khoang]
                    if not float(thap) <= float(gia_tri) <= float(cao):
                        _loi(
                            bao_cao,
                            f"sample[{id_mau}] {ten}.{khoa} ngoai khoang",
                        )

    bao_cao["checks"]["sample_count"] = len(cac_hang)
    return bao_cao


def xac_thuc_cap(hang, goc_dau_ra):
    bao_cao = _bao_cao()
    thu_muc_goc = Path(goc_dau_ra)
    id_mau = hang.get("sample_id", "unknown")
    chieu_rong = int(hang.get("width", 0))
    chieu_cao = int(hang.get("height", 0))
    che_do_ky_vong = hang.get("mode", "RGB")
    cac_kenh_ky_vong = 1 if che_do_ky_vong == "L" else 3

    cac_duong_dan = {
        "clean": thu_muc_goc / "generated" / hang.get("clean_filename", ""),
        "degraded": thu_muc_goc / "generated" / hang.get("degraded_filename", ""),
    }
    if hang.get("mask_filename"):
        cac_duong_dan["mask"] = thu_muc_goc / "generated" / hang["mask_filename"]

    cac_mang = {}
    for ten, duong_dan in cac_duong_dan.items():
        if not duong_dan.is_file():
            _loi(bao_cao, f"sample[{id_mau}] thieu file {ten}")
            continue
        try:
            cac_mang[ten], _ = _tai_mang(duong_dan)
        except Exception as loi:
            _loi(bao_cao, f"sample[{id_mau}] doc loi {ten}: {loi}")

    for ten in ("clean", "degraded"):
        mang = cac_mang.get(ten)
        if mang is None:
            continue
        if mang.shape[:2] != (chieu_cao, chieu_rong):
            _loi(bao_cao, f"sample[{id_mau}] {ten} sai kich thuoc")
        if mang.shape[2] != cac_kenh_ky_vong:
            _loi(bao_cao, f"sample[{id_mau}] {ten} sai so kenh")
        if mang.dtype != np.uint8:
            _loi(bao_cao, f"sample[{id_mau}] {ten} khong phai uint8")
        if mang.min() < 0 or mang.max() > 255:
            _loi(bao_cao, f"sample[{id_mau}] {ten} ngoai [0,255]")

    sach = cac_mang.get("clean")
    bi_suy_giam = cac_mang.get("degraded")
    if sach is not None and bi_suy_giam is not None and sach.shape != bi_suy_giam.shape:
        _loi(bao_cao, f"sample[{id_mau}] cap clean/degraded khong khop shape")

    mat_na = cac_mang.get("mask")
    if mat_na is not None:
        if mat_na.ndim != 2 or mat_na.shape != (chieu_cao, chieu_rong):
            _loi(bao_cao, f"sample[{id_mau}] mask sai kich thuoc")
        else:
            if mat_na.dtype != np.uint8:
                _loi(bao_cao, f"sample[{id_mau}] mask khong phai uint8")
            cac_gia_tri = np.unique(mat_na)
            if cac_gia_tri.min() < 0 or cac_gia_tri.max() > 255:
                _loi(bao_cao, f"sample[{id_mau}] mask ngoai [0,255]")
            if not np.isin(cac_gia_tri, (0, 255)).all():
                _canh_bao(bao_cao, f"sample[{id_mau}] mask co gia tri trung gian")

    return bao_cao


def xac_thuc_chia(cac_chia, cac_hang):
    bao_cao = _bao_cao()
    try:
        chi_so = chia_chi_so(cac_chia)
    except ValueError as loi:
        _loi(bao_cao, str(loi))
        return bao_cao

    for hang in cac_hang:
        id_nguon = hang.get("source_id")
        ky_vong = chi_so.get(id_nguon)
        if ky_vong is None:
            _loi(bao_cao, f"sample[{hang.get('sample_id')}] source khong co trong split")
        elif hang.get("split") != ky_vong:
            _loi(bao_cao, f"sample[{hang.get('sample_id')}] split khong khop")

    bao_cao["checks"]["split_counts"] = {
        ten: len(ids) for ten, ids in cac_chia.items()
    }
    return bao_cao


def xac_thuc_bo_du_lieu(goc_dau_ra):
    thu_muc_goc = Path(goc_dau_ra)
    ket_qua = _bao_cao()

    duong_dan_manifest = thu_muc_goc / "manifests" / "source_manifest.json"
    if not duong_dan_manifest.is_file():
        _loi(ket_qua, "thieu source_manifest.json")
        manifest = {}
    else:
        manifest = doc_json(duong_dan_manifest)

    duong_dan_mau = thu_muc_goc / "metadata" / "samples.jsonl"
    if not duong_dan_mau.is_file():
        _loi(ket_qua, "thieu samples.jsonl")
        cac_hang = []
    else:
        cac_hang = doc_jsonl(duong_dan_mau)

    duong_dan_chia = thu_muc_goc / "splits" / "split_manifest.json"
    if not duong_dan_chia.is_file():
        _loi(ket_qua, "thieu split_manifest.json")
        cac_chia = {"train": [], "val": [], "test": []}
    else:
        cac_chia = {
            ten: doc_json(thu_muc_goc / "splits" / f"{ten}.json")
            for ten in ("train", "val", "test")
        }

    cac_phan = [xac_thuc_manifest_nguon(manifest), xac_thuc_sieu_du_lieu(cac_hang)]
    cac_phan.append(xac_thuc_chia(cac_chia, cac_hang))
    for hang in cac_hang:
        cac_phan.append(xac_thuc_cap(hang, thu_muc_goc))

    for phan in cac_phan:
        ket_qua["errors"].extend(phan["errors"])
        ket_qua["warnings"].extend(phan["warnings"])
        ket_qua["checks"].update(phan["checks"])
    ket_qua["ok"] = not ket_qua["errors"]
    return ket_qua
