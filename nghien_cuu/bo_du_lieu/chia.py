from pathlib import Path

import numpy as np

from nghien_cuu.bo_du_lieu.cau_hinh import de_xuat_cac_ti_le_chia
from nghien_cuu.bo_du_lieu.manifest import doc_json, ghi_json


def cap_phat_cac_so_luong(so_luong, cac_ti_le):
    so_luong = int(so_luong)
    tong = sum(float(gia_tri) for gia_tri in cac_ti_le.values())
    if abs(tong - 1.0) > 1e-6:
        raise ValueError("tong ty le split phai bang 1")
    san = {ten: int(so_luong * float(gia_tri)) for ten, gia_tri in cac_ti_le.items()}
    phan_du = so_luong - sum(san.values())
    thu_tu = sorted(
        cac_ti_le,
        key=lambda ten: so_luong * float(cac_ti_le[ten]) - san[ten],
        reverse=True,
    )
    for ten in thu_tu[:phan_du]:
        san[ten] += 1
    return san


def chia_cac_nguon(cac_nguon, *, hat_giong, cac_ti_le=None):
    ids = sorted(str(nguon["source_id"]) for nguon in cac_nguon)
    if len(ids) != len(set(ids)):
        raise ValueError("source_id bi trung")

    if cac_ti_le is None:
        de_xuat = de_xuat_cac_ti_le_chia(len(ids))
        cac_ti_le = de_xuat["ratios"]
        ghi_chu = de_xuat["note"]
    else:
        ghi_chu = "ty le do nguoi dung cau hinh"

    cac_so_luong = cap_phat_cac_so_luong(len(ids), cac_ti_le)
    bo_sinh_ngau_nhien = np.random.default_rng(int(hat_giong))
    co_thu_tu = ids[:]
    bo_sinh_ngau_nhien.shuffle(co_thu_tu)

    cac_chia = {}
    con_tro = 0
    for ten in ("train", "val", "test"):
        kich_thuoc = cac_so_luong[ten]
        cac_chia[ten] = co_thu_tu[con_tro : con_tro + kich_thuoc]
        con_tro += kich_thuoc

    sieu_du_lieu = {
        "seed": int(hat_giong),
        "ratios": cac_ti_le,
        "counts": cac_so_luong,
        "note": ghi_chu,
        "split_by": "source_id",
    }
    return cac_chia, sieu_du_lieu


def ghi_cac_chia(goc_dau_ra, cac_chia, sieu_du_lieu):
    thu_muc_goc = Path(goc_dau_ra)
    for ten, ids in cac_chia.items():
        ghi_json(thu_muc_goc / "splits" / f"{ten}.json", ids)
    ghi_json(thu_muc_goc / "splits" / "split_manifest.json", sieu_du_lieu)
    return thu_muc_goc / "splits" / "split_manifest.json"


def doc_cac_chia(goc_dau_ra):
    thu_muc_goc = Path(goc_dau_ra)
    sieu_du_lieu = doc_json(thu_muc_goc / "splits" / "split_manifest.json")
    cac_chia = {
        ten: doc_json(thu_muc_goc / "splits" / f"{ten}.json")
        for ten in ("train", "val", "test")
    }
    return cac_chia, sieu_du_lieu


def chia_chi_so(cac_chia):
    chi_so = {}
    for ten, ids in cac_chia.items():
        for id_nguon in ids:
            if id_nguon in chi_so:
                raise ValueError(f"source_id nam trong nhieu split: {id_nguon}")
            chi_so[id_nguon] = ten
    return chi_so
