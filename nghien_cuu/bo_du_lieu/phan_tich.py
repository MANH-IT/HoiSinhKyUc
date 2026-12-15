from collections import Counter
from pathlib import Path

import numpy as np

from nghien_cuu.bo_du_lieu.manifest import doc_json, doc_jsonl, ghi_json


def _thong_ke(cac_gia_tri):
    cac_gia_tri = np.asarray([float(gia_tri) for gia_tri in cac_gia_tri], dtype=np.float64)
    if cac_gia_tri.size == 0:
        return {"count": 0}
    return {
        "count": int(cac_gia_tri.size),
        "min": round(float(cac_gia_tri.min()), 6),
        "max": round(float(cac_gia_tri.max()), 6),
        "mean": round(float(cac_gia_tri.mean()), 6),
        "median": round(float(np.median(cac_gia_tri)), 6),
    }


def _luoc_do(cac_gia_tri, ngan=8):
    cac_gia_tri = np.asarray([float(gia_tri) for gia_tri in cac_gia_tri], dtype=np.float64)
    if cac_gia_tri.size == 0:
        return []
    cac_so_luong, cac_canh = np.histogram(cac_gia_tri, bins=ngan)
    return [
        {
            "from": round(float(cac_canh[chi_so]), 6),
            "to": round(float(cac_canh[chi_so + 1]), 6),
            "count": int(cac_so_luong[chi_so]),
        }
        for chi_so in range(len(cac_so_luong))
    ]


def phan_tich_bo_du_lieu(goc_dau_ra):
    thu_muc_goc = Path(goc_dau_ra)
    cac_hang = doc_jsonl(thu_muc_goc / "metadata" / "samples.jsonl")
    manifest_nguon = doc_json(thu_muc_goc / "manifests" / "source_manifest.json")

    cac_kich_thuoc = Counter((int(hang["width"]), int(hang["height"])) for hang in cac_hang)
    cac_ho_so = Counter(hang["profile"] for hang in cac_hang)
    cac_chia = Counter(hang.get("split", "unknown") for hang in cac_hang)
    cac_phep_toan = Counter()
    nhieu = []
    lam_mo = []
    cac_so_luong_vet_xuoc = []
    cac_so_luong_thieu = []
    dien_tich_thieu = []
    chat_luong_jpeg = []
    ti_le_do_phan_giai = []
    do_sang = []
    tuong_phan = []
    gamma_phai_mau = []
    cuong_do_vet_xuoc = []

    for hang in cac_hang:
        for phep in hang.get("operations", []):
            ten = phep["name"]
            cac_phep_toan[ten] += 1
            cac_tham_so = phep.get("params", {})
            if ten == "noise":
                nhieu.append(cac_tham_so["sigma"])
            elif ten == "blur":
                lam_mo.append(cac_tham_so["sigma"])
            elif ten == "scratches":
                cac_so_luong_vet_xuoc.append(cac_tham_so["count"])
                for chi_tiet in phep.get("details", []):
                    cuong_do_vet_xuoc.append(chi_tiet.get("intensity", 0.0))
            elif ten == "missing":
                cac_so_luong_thieu.append(cac_tham_so["count"])
                for chi_tiet in phep.get("details", []):
                    dien_tich_thieu.append(chi_tiet.get("area_fraction", 0.0))
            elif ten == "jpeg":
                chat_luong_jpeg.append(cac_tham_so["quality"])
            elif ten == "resolution":
                ti_le_do_phan_giai.append(cac_tham_so["scale"])
            elif ten == "fading":
                do_sang.append(cac_tham_so["brightness"])
                tuong_phan.append(cac_tham_so["contrast"])
                gamma_phai_mau.append(cac_tham_so["gamma"])

    bao_cao = {
        "scope": "synthetic degradation statistics only; not real historical image statistics",
        "counts": {
            "source_images": int(len(manifest_nguon.get("sources", []))),
            "generated_pairs": int(len(cac_hang)),
            "splits": dict(cac_chia),
        },
        "size_distribution": [
            {"width": chieu_rong, "height": chieu_cao, "count": so_luong}
            for (chieu_rong, chieu_cao), so_luong in sorted(cac_kich_thuoc.items())
        ],
        "profile_distribution": dict(cac_ho_so),
        "operation_distribution": dict(cac_phep_toan),
        "parameter_statistics": {
            "noise_sigma_levels": _thong_ke(nhieu),
            "blur_sigma": _thong_ke(lam_mo),
            "scratch_count": _thong_ke(cac_so_luong_vet_xuoc),
            "scratch_intensity": _thong_ke(cuong_do_vet_xuoc),
            "missing_count": _thong_ke(cac_so_luong_thieu),
            "missing_area_fraction": _thong_ke(dien_tich_thieu),
            "jpeg_quality": _thong_ke(chat_luong_jpeg),
            "resolution_scale": _thong_ke(ti_le_do_phan_giai),
            "fading_brightness": _thong_ke(do_sang),
            "fading_contrast": _thong_ke(tuong_phan),
            "fading_gamma": _thong_ke(gamma_phai_mau),
        },
        "histograms": {
            "noise_sigma_levels": _luoc_do(nhieu),
            "blur_sigma": _luoc_do(lam_mo),
            "jpeg_quality": _luoc_do(chat_luong_jpeg),
            "resolution_scale": _luoc_do(ti_le_do_phan_giai),
        },
    }
    return bao_cao


def ghi_phan_tich(goc_dau_ra):
    thu_muc_goc = Path(goc_dau_ra)
    bao_cao = phan_tich_bo_du_lieu(thu_muc_goc)
    ghi_json(thu_muc_goc / "reports" / "analysis.json", bao_cao)
    return bao_cao
