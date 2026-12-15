from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nghien_cuu.bo_du_lieu.manifest import doc_jsonl


def _bang(mang, kich_thuoc):
    che_do = "L" if np.asarray(mang).ndim == 2 else "RGB"
    anh = Image.fromarray(np.asarray(mang), mode=che_do)
    anh.thumbnail((kich_thuoc, kich_thuoc))
    khung_ve = Image.new("RGB", (kich_thuoc, kich_thuoc), (24, 24, 24))
    if che_do == "L":
        khung_ve.paste(anh.convert("RGB"), ((kich_thuoc - anh.width) // 2, (kich_thuoc - anh.height) // 2))
    else:
        khung_ve.paste(anh, ((kich_thuoc - anh.width) // 2, (kich_thuoc - anh.height) // 2))
    return khung_ve


def _cac_dong_tham_so(hang):
    cac_dong = [
        f"sample: {hang['sample_id']}",
        f"source: {hang['source_id']}",
        f"profile: {hang['profile']}  split: {hang.get('split', '?')}",
        f"seed: {hang['seed']}",
    ]
    for phep in hang.get("operations", []):
        cac_dong.append(f"- {phep['name']}: {phep.get('params', {})}")
    return cac_dong


def tao_trang_so_sanh(sach, bi_suy_giam, mat_na, hang, duong_dan_dau_ra, *, kich_thuoc_bang=256):
    cac_bang = [
        ("Clean", sach),
        ("Degraded", bi_suy_giam),
        ("Damage mask", mat_na if mat_na is not None else np.zeros(sach.shape[:2], dtype=np.uint8)),
    ]
    le = 12
    tieu_de = 28
    chan_trang = 20 + 16 * min(len(_cac_dong_tham_so(hang)), 12)
    chieu_rong = len(cac_bang) * kich_thuoc_bang + (len(cac_bang) + 1) * le
    chieu_cao = tieu_de + kich_thuoc_bang + chan_trang
    trang = Image.new("RGB", (chieu_rong, chieu_cao), (240, 240, 240))
    ve = ImageDraw.Draw(trang)

    for chi_so, (nhan_ten, mang) in enumerate(cac_bang):
        x = le + chi_so * (kich_thuoc_bang + le)
        trang.paste(_bang(mang, kich_thuoc_bang), (x, tieu_de))
        ve.text((x, 8), nhan_ten, fill=(10, 10, 10))

    y = tieu_de + kich_thuoc_bang + 8
    for dong in _cac_dong_tham_so(hang)[:12]:
        ve.text((le, y), dong, fill=(20, 20, 20))
        y += 16

    duong_dan_dau_ra = Path(duong_dan_dau_ra)
    duong_dan_dau_ra.parent.mkdir(parents=True, exist_ok=True)
    trang.save(duong_dan_dau_ra, format="PNG")
    return duong_dan_dau_ra


def dung_cac_trang_kiem_tra(goc_dau_ra, *, gioi_han=8):
    thu_muc_goc = Path(goc_dau_ra)
    cac_hang = doc_jsonl(thu_muc_goc / "metadata" / "samples.jsonl")
    cac_duong_dan = []

    for hang in cac_hang[: int(gioi_han)]:
        duong_dan_sach = thu_muc_goc / "generated" / hang["clean_filename"]
        duong_dan_bi_suy_giam = thu_muc_goc / "generated" / hang["degraded_filename"]
        with Image.open(duong_dan_sach) as anh:
            sach = np.asarray(anh.convert("RGB"))
        with Image.open(duong_dan_bi_suy_giam) as anh:
            bi_suy_giam = np.asarray(anh.convert("RGB"))
        mat_na = None
        if hang.get("mask_filename"):
            duong_dan_mat_na = thu_muc_goc / "generated" / hang["mask_filename"]
            with Image.open(duong_dan_mat_na) as anh:
                mat_na = np.asarray(anh.convert("L"))
        duong_dan_dau_ra = thu_muc_goc / "generated" / "inspection" / f"{hang['sample_id']}.png"
        cac_duong_dan.append(
            tao_trang_so_sanh(sach, bi_suy_giam, mat_na, hang, duong_dan_dau_ra)
        )
    return cac_duong_dan
