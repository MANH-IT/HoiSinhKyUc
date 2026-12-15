from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu import suy_giam as deg
from nghien_cuu.bo_du_lieu.cau_hinh import (
    PHIEN_BAN_BO_MAY,
    THU_TU_PHEP_TOAN,
    CAC_HO_SO,
    suy_ra_hat_giong,
    tao_luu_tru,
    xac_thuc_ho_so,
)
from nghien_cuu.bo_du_lieu.nap import tai_anh, tep_sha256
from nghien_cuu.bo_du_lieu.manifest import tao_sieu_du_lieu_mau, doc_jsonl, ghi_json, ghi_jsonl


def _dong_nhat(bo_sinh_ngau_nhien, khoang_gia_tri):
    return float(bo_sinh_ngau_nhien.uniform(float(khoang_gia_tri[0]), float(khoang_gia_tri[1])))


def _so_nguyen(bo_sinh_ngau_nhien, khoang_gia_tri):
    return int(bo_sinh_ngau_nhien.integers(int(khoang_gia_tri[0]), int(khoang_gia_tri[1]) + 1))


def cac_phep_toan_mau(ho_so, hat_giong, *, xao_tron=True):
    ho_so = xac_thuc_ho_so(ho_so)
    bo_sinh_ngau_nhien = np.random.default_rng(int(hat_giong))
    da_chon = []
    for ten in THU_TU_PHEP_TOAN:
        if bo_sinh_ngau_nhien.random() <= float(ho_so[ten]["probability"]):
            da_chon.append(ten)
    if xao_tron:
        jpeg_khong = [ten for ten in da_chon if ten != "jpeg"]
        bo_sinh_ngau_nhien.shuffle(jpeg_khong)
        co_thu_tu = jpeg_khong + (["jpeg"] if "jpeg" in da_chon else [])
    else:
        co_thu_tu = [ten for ten in THU_TU_PHEP_TOAN if ten in da_chon]

    cac_phep_toan = []
    for chi_so, ten in enumerate(co_thu_tu):
        cau_hinh = ho_so[ten]
        cac_tham_so = {}
        if ten == "noise":
            cac_tham_so["sigma"] = round(_dong_nhat(bo_sinh_ngau_nhien, cau_hinh["sigma_range"]), 6)
        elif ten == "blur":
            sigma = _dong_nhat(bo_sinh_ngau_nhien, cau_hinh["sigma_range"])
            cac_tham_so["sigma"] = round(sigma, 6)
            cac_tham_so["radius"] = max(1, int(np.ceil(3.0 * sigma)))
        elif ten == "resolution":
            cac_tham_so["scale"] = round(_dong_nhat(bo_sinh_ngau_nhien, cau_hinh["scale_range"]), 6)
            cac_tham_so["down_filter"] = "BILINEAR"
            cac_tham_so["up_filter"] = "BICUBIC"
        elif ten == "scratches":
            cac_tham_so["count"] = _so_nguyen(bo_sinh_ngau_nhien, cau_hinh["count_range"])
            cac_tham_so["width_range"] = list(cau_hinh["width_range"])
            cac_tham_so["length_range"] = list(cau_hinh["length_range"])
            cac_tham_so["intensity_range"] = list(cau_hinh["intensity_range"])
        elif ten == "missing":
            cac_tham_so["count"] = _so_nguyen(bo_sinh_ngau_nhien, cau_hinh["count_range"])
            cac_tham_so["area_range"] = list(cau_hinh["area_range"])
            cac_tham_so["irregularity_range"] = list(cau_hinh["irregularity_range"])
            cac_tham_so["fill_level"] = round(
                _dong_nhat(bo_sinh_ngau_nhien, cau_hinh["fill_level_range"]), 6
            )
        elif ten == "fading":
            cac_tham_so["brightness"] = round(
                _dong_nhat(bo_sinh_ngau_nhien, cau_hinh["brightness_range"]), 6
            )
            cac_tham_so["contrast"] = round(_dong_nhat(bo_sinh_ngau_nhien, cau_hinh["contrast_range"]), 6)
            cac_tham_so["gamma"] = round(_dong_nhat(bo_sinh_ngau_nhien, cau_hinh["gamma_range"]), 6)
        elif ten == "jpeg":
            cac_tham_so["quality"] = _so_nguyen(bo_sinh_ngau_nhien, cau_hinh["quality_range"])
            cac_tham_so["subsampling"] = int(
                bo_sinh_ngau_nhien.choice(np.asarray(cau_hinh["subsampling_options"], dtype=np.int64))
            )
        cac_phep_toan.append(
            {
                "name": ten,
                "params": cac_tham_so,
                "seed_index": chi_so,
                "seed": suy_ra_hat_giong(int(hat_giong), ten, chi_so),
            }
        )
    return cac_phep_toan


def ghep_suy_giam(anh, cac_phep_toan):
    hien_tai = np.asarray(anh).copy()
    mat_na_hu_hai = np.zeros(hien_tai.shape[:2], dtype=np.uint8)

    for phep_toan in cac_phep_toan:
        ten = phep_toan["name"]
        cac_tham_so = phep_toan["params"]
        hat_giong = int(phep_toan["seed"])

        if ten == "noise":
            hien_tai = deg.them_nhieu_gauss(
                hien_tai,
                sigma=cac_tham_so["sigma"],
                hat_giong=hat_giong,
            )
        elif ten == "blur":
            hien_tai = deg.suy_giam_lam_mo_gauss(
                hien_tai,
                sigma=cac_tham_so["sigma"],
                ban_kinh=cac_tham_so.get("radius"),
            )
        elif ten == "resolution":
            hien_tai = deg.suy_giam_do_phan_giai(
                hien_tai,
                ti_le=cac_tham_so["scale"],
                loc_xuong=cac_tham_so.get("down_filter", "BILINEAR"),
                loc_phong_len=cac_tham_so.get("up_filter", "BICUBIC"),
            )
        elif ten == "fading":
            hien_tai = deg.ap_dung_phai_mau(
                hien_tai,
                do_sang=cac_tham_so["brightness"],
                tuong_phan=cac_tham_so["contrast"],
                gamma=cac_tham_so["gamma"],
            )
        elif ten == "scratches":
            hien_tai, mat_na_vet_xuoc, cac_chi_tiet = deg.them_cac_vet_xuoc(
                hien_tai,
                so_luong=cac_tham_so["count"],
                khoang_chieu_rong=cac_tham_so["width_range"],
                khoang_do_dai=cac_tham_so["length_range"],
                khoang_cuong_do=cac_tham_so["intensity_range"],
                hat_giong=hat_giong,
            )
            phep_toan["details"] = cac_chi_tiet
            mat_na_hu_hai = np.maximum(mat_na_hu_hai, mat_na_vet_xuoc)
        elif ten == "missing":
            mat_na_thieu, cac_chi_tiet = deg.tao_mat_na_thieu(
                hien_tai,
                so_luong=cac_tham_so["count"],
                khoang_dien_tich=cac_tham_so["area_range"],
                khoang_do_bat_thuong=cac_tham_so["irregularity_range"],
                hat_giong=hat_giong,
            )
            phep_toan["details"] = cac_chi_tiet
            hien_tai = deg.ap_dung_mat_na_thieu(
                hien_tai,
                mat_na_thieu,
                muc_do_to_day=cac_tham_so["fill_level"],
                sigma_nhieu=0.0,
                hat_giong=hat_giong,
            )
            mat_na_hu_hai = np.maximum(mat_na_hu_hai, mat_na_thieu)
        elif ten == "jpeg":
            hien_tai = deg.nen_du_lieu_jpeg(
                hien_tai,
                chat_luong=cac_tham_so["quality"],
                lay_mau_con=cac_tham_so["subsampling"],
            )
        else:
            raise ValueError(f"operation khong duoc ho tro: {ten}")

    return hien_tai, mat_na_hu_hai


def _ten_an_toan(gia_tri):
    return str(gia_tri).replace("/", "__").replace("\\", "__").replace(" ", "_")


def _luu_mang(duong_dan, mang):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    che_do = "L" if np.asarray(mang).ndim == 2 else "RGB"
    Image.fromarray(np.asarray(mang), mode=che_do).save(duong_dan, format="PNG")
    return duong_dan


def sinh_cap(
    nguon,
    goc_dau_ra,
    *,
    ten_ho_so,
    ho_so,
    hat_giong,
    chia,
    chi_so=0,
):
    thu_muc_goc = tao_luu_tru(goc_dau_ra)
    ho_so = xac_thuc_ho_so(ho_so)
    da_tai = tai_anh(nguon["source_path"])
    sach = da_tai["array"]

    cac_phep_toan = cac_phep_toan_mau(ho_so, hat_giong)
    bi_suy_giam, mat_na = ghep_suy_giam(sach, cac_phep_toan)

    nguon_an_toan = _ten_an_toan(nguon["source_id"])
    id_mau = f"{nguon_an_toan}__{_ten_an_toan(ten_ho_so)}__{hat_giong}"
    ten_sach = f"clean/{id_mau}.png"
    ten_bi_suy_giam = f"degraded/{id_mau}.png"
    ten_mat_na = f"masks/{id_mau}.png" if np.any(mat_na) else None

    duong_dan_sach = _luu_mang(thu_muc_goc / "generated" / ten_sach, sach)
    duong_dan_bi_suy_giam = _luu_mang(thu_muc_goc / "generated" / ten_bi_suy_giam, bi_suy_giam)
    if ten_mat_na is not None:
        _luu_mang(thu_muc_goc / "generated" / ten_mat_na, mat_na)

    sieu_du_lieu = tao_sieu_du_lieu_mau(
        nguon,
        id_mau=id_mau,
        hat_giong=int(hat_giong),
        ho_so=ten_ho_so,
        cac_phep_toan=cac_phep_toan,
        ten_tep_sach=ten_sach,
        ten_tep_bi_suy_giam=ten_bi_suy_giam,
        ten_tep_mat_na=ten_mat_na,
        chieu_rong=da_tai["width"],
        chieu_cao=da_tai["height"],
        che_do=da_tai["mode"],
    )
    sieu_du_lieu["split"] = chia
    sieu_du_lieu["source_index"] = int(chi_so)
    sieu_du_lieu["sha256_clean"] = tep_sha256(duong_dan_sach)
    sieu_du_lieu["sha256_degraded"] = tep_sha256(duong_dan_bi_suy_giam)
    if ten_mat_na is not None:
        sieu_du_lieu["sha256_mask"] = tep_sha256(thu_muc_goc / "generated" / ten_mat_na)
    return sieu_du_lieu


def sinh_bo_du_lieu(
    manifest_nguon,
    goc_dau_ra,
    cac_chia,
    *,
    ten_ho_so="moderate",
    hat_giong=20261125,
    chia="train",
    bat_dau=0,
    gioi_han=8,
    noi_them=False,
):
    if ten_ho_so not in CAC_HO_SO:
        raise ValueError("profile khong ton tai")
    gioi_han = int(gioi_han)
    if gioi_han < 1 or gioi_han > 64:
        raise ValueError("limit phai nam trong [1, 64]")
    bat_dau = int(bat_dau)
    if bat_dau < 0:
        raise ValueError("start khong duoc am")

    thu_muc_goc = tao_luu_tru(goc_dau_ra)
    ids_nguon = cac_chia.get(chia, [])
    ban_do_nguon = {
        str(nguon["source_id"]): nguon
        for nguon in manifest_nguon.get("sources", [])
    }
    da_chon = [
        ban_do_nguon[id_nguon]
        for id_nguon in ids_nguon[bat_dau : bat_dau + gioi_han]
        if id_nguon in ban_do_nguon
    ]

    cac_hang = []
    for chi_so, nguon in enumerate(da_chon, start=bat_dau):
        hat_giong_mau = suy_ra_hat_giong(int(hat_giong), "sample", chi_so)
        cac_hang.append(
            sinh_cap(
                nguon,
                thu_muc_goc,
                ten_ho_so=ten_ho_so,
                ho_so=CAC_HO_SO[ten_ho_so],
                hat_giong=hat_giong_mau,
                chia=chia,
                chi_so=chi_so,
            )
        )

    duong_dan_sieu_du_lieu = thu_muc_goc / "metadata" / "samples.jsonl"
    san_co = doc_jsonl(duong_dan_sieu_du_lieu) if noi_them and duong_dan_sieu_du_lieu.exists() else []
    ids_da_biet = {hang["sample_id"] for hang in san_co}
    cac_hang_tat_ca = san_co + [hang for hang in cac_hang if hang["sample_id"] not in ids_da_biet]
    ghi_jsonl(duong_dan_sieu_du_lieu, cac_hang_tat_ca)
    tom_tat = {
        "engine_version": PHIEN_BAN_BO_MAY,
        "profile": ten_ho_so,
        "seed": int(hat_giong),
        "split": chia,
        "start": bat_dau,
        "limit": gioi_han,
        "generated": len(cac_hang),
        "total_metadata_rows": len(cac_hang_tat_ca),
    }
    ghi_json(thu_muc_goc / "manifests" / "generated_manifest.json", tom_tat)
    return cac_hang, duong_dan_sieu_du_lieu
