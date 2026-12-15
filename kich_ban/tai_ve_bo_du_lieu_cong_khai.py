import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

GOC_DU_AN = Path(__file__).resolve().parents[1]
API = "https://huggingface.co/api/datasets"
PHAN_GIAI = "https://huggingface.co/datasets"

BO_DU_LIEU_MAC_DINH = "pouya-haghi/celeba-hq-1k"

CAC_MAU_DAT_SAN = {
    "celeba-hq-1k": "pouya-haghi/celeba-hq-1k",
    "celeba-hq-1.5k": "PhilSad/celeba-hq-1.5k",
    "celeba-hq-256": "korexyz/celeba-hq-256x256",
    "ffhq-256": "merkol/ffhq-256",
}


def _cac_tieu_de():
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def cac_tep_parquet_danh_sach(bo_du_lieu):
    url = f"{API}/{bo_du_lieu}/tree/main/data"
    dap_ung = requests.get(url, headers=_cac_tieu_de(), timeout=30)
    dap_ung.raise_for_status()
    cac_tep = [phan_tu["path"] for phan_tu in dap_ung.json() if phan_tu.get("type") == "file"]
    cac_tep = [f for f in cac_tep if f.endswith(".parquet")]
    if not cac_tep:
        raise SystemExit(f"Khong tim thay file parquet trong dataset: {bo_du_lieu}")
    return sorted(cac_tep)


def tai_ve(url, dich, so_lan_thu=3):
    for lan_thu in range(1, so_lan_thu + 1):
        try:
            with requests.get(url, headers=_cac_tieu_de(), stream=True, timeout=60) as r:
                r.raise_for_status()
                tong = int(r.headers.get("content-length", 0))
                with dich.open("wb") as f:
                    xong = 0
                    for manh in r.iter_content(chunk_size=1024 * 1024):
                        if not manh:
                            continue
                        f.write(manh)
                        xong += len(manh)
                        if tong:
                            phan_tram = xong * 100 / tong
                            sys.stdout.write(f"\r  {dich.name}: {phan_tram:5.1f}% ({xong/1e6:.0f}/{tong/1e6:.0f} MB)")
                            sys.stdout.flush()
            sys.stdout.write("\n")
            return dich
        except Exception as exc:
            if lan_thu == so_lan_thu:
                raise
            print(f"\n  Loi tai ({exc}); thu lai {lan_thu}/{so_lan_thu}...")
            time.sleep(2 * lan_thu)
    return dich


def byte_anh(gia_tri):
    if gia_tri is None:
        return None
    if isinstance(gia_tri, dict):
        gia_tri = gia_tri.get("bytes")
    if isinstance(gia_tri, (bytes, bytearray)):
        return bytes(gia_tri)
    if isinstance(gia_tri, np.ndarray):
        return None
    return None


def tim_cot_anh(bang):
    for ten in bang.column_names:
        truong = bang.schema.field(ten)
        t = truong.type
        if str(t) == "binary":
            return ten
        if hasattr(t, "field") and any(f.name == "bytes" for f in t):
            return ten
    return None


def trich_cac_anh(duong_dan_parquet, thu_muc_dau_ra, gioi_han, doi_kich_thuoc, dinh_dang, chi_so_bat_dau):
    bang = pq.read_table(duong_dan_parquet)
    cot = tim_cot_anh(bang)
    if cot is None:
        raise SystemExit(f"Khong tim thay cot anh trong {duong_dan_parquet.name}")
    cac_gia_tri = bang.column(cot).to_pylist()
    da_luu = 0
    for gia_tri in cac_gia_tri:
        if gioi_han and chi_so_bat_dau + da_luu >= gioi_han:
            break
        tho = byte_anh(gia_tri)
        if not tho:
            continue
        try:
            with Image.open(io.BytesIO(tho)) as hinh_anh:
                hinh_anh = hinh_anh.convert("RGB")
                if doi_kich_thuoc > 0:
                    hinh_anh = hinh_anh.resize((doi_kich_thuoc, doi_kich_thuoc), Image.LANCZOS)
                ten = f"{chi_so_bat_dau + da_luu:06d}.{dinh_dang}"
                hinh_anh.save(thu_muc_dau_ra / ten, format=dinh_dang.upper(), quality=95)
                da_luu += 1
        except Exception:
            continue
    return da_luu


def chinh():
    bo_phan_tich = argparse.ArgumentParser(
        description="Tai subset dataset khuon mat cong khai tu HuggingFace de thu nghiem",
    )
    bo_phan_tich.add_argument(
        "--dataset",
        default=BO_DU_LIEU_MAC_DINH,
        help=f"ID tren HuggingFace hoac preset: {', '.join(CAC_MAU_DAT_SAN)}", dest="bo_du_lieu",
    )
    bo_phan_tich.add_argument("--limit", type=int, default=200, help="So anh toi da (0 = khong gioi han)", dest="gioi_han")
    bo_phan_tich.add_argument("--output", default=None, help="Thu muc luu anh", dest="dau_ra")
    bo_phan_tich.add_argument("--resize", type=int, default=0, help="Resize ve kich thuoc vuong (0 = giu nguyen)")
    bo_phan_tich.add_argument("--format", choices=["png", "jpg"], default="png")
    bo_phan_tich.add_argument("--keep-parquet", action="store_true", help="Giu lai file parquet da tai", dest="giu_parquet")
    tham_so = bo_phan_tich.parse_args()

    bo_du_lieu = CAC_MAU_DAT_SAN.get(tham_so.bo_du_lieu, tham_so.bo_du_lieu)
    ma_ngan = bo_du_lieu.replace("/", "__")
    thu_muc_dau_ra = Path(tham_so.dau_ra) if tham_so.dau_ra else GOC_DU_AN / "data" / "raw" / "public" / ma_ngan
    thu_muc_bo_nho_dem = thu_muc_dau_ra / ".cache"
    thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)
    thu_muc_bo_nho_dem.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {bo_du_lieu}")
    print(f"Output:  {thu_muc_dau_ra}")
    cac_tep = cac_tep_parquet_danh_sach(bo_du_lieu)
    print(f"Parquet: {len(cac_tep)} file")

    tong_da_luu = 0
    for duong_dan in cac_tep:
        if tham_so.gioi_han and tong_da_luu >= tham_so.gioi_han:
            break
        if duong_dan.startswith("data/validation") and tong_da_luu > 0 and tham_so.gioi_han:
            continue
        dich = thu_muc_bo_nho_dem / Path(duong_dan).name
        if not dich.exists():
            print(f"Tai {duong_dan} ...")
            tai_ve(f"{PHAN_GIAI}/{bo_du_lieu}/resolve/main/{duong_dan}", dich)
        da_luu = trich_cac_anh(dich, thu_muc_dau_ra, tham_so.gioi_han, tham_so.resize, tham_so.format, tong_da_luu)
        tong_da_luu += da_luu
        print(f"  -> {da_luu} anh (tong {tong_da_luu})")
        if not tham_so.giu_parquet:
            dich.unlink(missing_ok=True)

    manifest = {
        "dataset": bo_du_lieu,
        "source": f"https://huggingface.co/datasets/{bo_du_lieu}",
        "count": tong_da_luu,
        "resize": tham_so.resize,
        "format": tham_so.format,
        "note": "Dataset cong khai chi de thu nghiem; kiem tra license truoc khi dung thuong mai.",
    }
    (thu_muc_dau_ra / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDa luu {tong_da_luu} anh tai {thu_muc_dau_ra}")
    print(f"Manifest: {thu_muc_dau_ra / 'manifest.json'}")


if __name__ == "__main__":
    chinh()
