import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

GOC_DU_AN = Path(__file__).resolve().parents[1]
DAU_RA_MAC_DINH = GOC_DU_AN / "data" / "face_dataset"

DUOI_ANH = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def cac_anh_danh_sach(thu_muc_dau_vao: Path):
    cac_tep = [p for p in sorted(thu_muc_dau_vao.rglob("*")) if p.suffix.lower() in DUOI_ANH]
    return cac_tep


def phat_hien_cat_mat(anh, kich_thuoc: int, ti_le: float = 1.3):
    h, w = anh.shape[:2]
    da_phat_hien = False
    try:
        tep_tang = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        bo_phat_hien = cv2.CascadeClassifier(str(tep_tang))
        if not bo_phat_hien.empty():
            xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
            khuon_mat = bo_phat_hien.detectMultiScale(xam, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if len(khuon_mat) > 0:
                x, y, fw, fh = max(khuon_mat, key=lambda f: f[2] * f[3])
                cx, cy = x + fw / 2, y + fh / 2
                canh = int(max(fw, fh) * ti_le)
                da_phat_hien = True
            else:
                khuon_mat = ()
        else:
            khuon_mat = ()
    except Exception:
        khuon_mat = ()
    if not da_phat_hien:
        cx, cy = w / 2, h / 2
        canh = int(min(w, h) * 0.9)
    x0 = int(round(cx - canh / 2))
    y0 = int(round(cy - canh / 2))
    x1 = x0 + canh
    y1 = y0 + canh
    l_dem = max(0, -x0)
    t_dem = max(0, -y0)
    r_dem = max(0, x1 - w)
    b_dem = max(0, y1 - h)
    if any([l_dem, t_dem, r_dem, b_dem]):
        anh = cv2.copyMakeBorder(anh, t_dem, b_dem, l_dem, r_dem, cv2.BORDER_REFLECT_101)
        x0 += l_dem
        x1 += l_dem
        y0 += t_dem
        y1 += t_dem
    cat = anh[y0:y1, x0:x1]
    cat = cv2.resize(cat, (kich_thuoc, kich_thuoc), interpolation=cv2.INTER_AREA)
    return cat, da_phat_hien


def lam_suy_giam(anh, bo_sinh_ngau_nhien: np.random.Generator):
    ra = anh.astype(np.float32)
    # blur
    if bo_sinh_ngau_nhien.random() < 0.8:
        k = int(bo_sinh_ngau_nhien.choice([3, 5, 7]))
        if bo_sinh_ngau_nhien.random() < 0.5:
            ra = cv2.GaussianBlur(ra, (k, k), bo_sinh_ngau_nhien.uniform(0.5, 2.0))
        else:
            ra = cv2.blur(ra, (k, k))
    # downscale-upscale
    if bo_sinh_ngau_nhien.random() < 0.7:
        h, w = ra.shape[:2]
        ti_le = bo_sinh_ngau_nhien.uniform(0.25, 0.7)
        nho = cv2.resize(ra, (max(1, int(w * ti_le)), max(1, int(h * ti_le))), interpolation=cv2.INTER_LINEAR)
        ra = cv2.resize(nho, (w, h), interpolation=cv2.INTER_LINEAR)
    # noise
    if bo_sinh_ngau_nhien.random() < 0.7:
        sigma = bo_sinh_ngau_nhien.uniform(3, 20)
        nhieu = bo_sinh_ngau_nhien.normal(0, sigma, ra.shape).astype(np.float32)
        ra = ra + nhieu
    # contrast/brightness
    if bo_sinh_ngau_nhien.random() < 0.5:
        alpha = bo_sinh_ngau_nhien.uniform(0.7, 1.3)
        beta = bo_sinh_ngau_nhien.uniform(-20, 20)
        ra = ra * alpha + beta
    ra = np.clip(ra, 0, 255).astype(np.uint8)
    # jpeg artifacts
    if bo_sinh_ngau_nhien.random() < 0.8:
        chat_luong = int(bo_sinh_ngau_nhien.integers(30, 85))
        _, ma_hoa = cv2.imencode(".jpg", ra, [int(cv2.IMWRITE_JPEG_QUALITY), chat_luong])
        ra = cv2.imdecode(ma_hoa, cv2.IMREAD_COLOR)
    # random scratches/dots
    if bo_sinh_ngau_nhien.random() < 0.3:
        h, w = ra.shape[:2]
        for _ in range(int(bo_sinh_ngau_nhien.integers(1, 4))):
            p0 = (int(bo_sinh_ngau_nhien.integers(0, w)), int(bo_sinh_ngau_nhien.integers(0, h)))
            p1 = (int(bo_sinh_ngau_nhien.integers(0, w)), int(bo_sinh_ngau_nhien.integers(0, h)))
            mau = int(bo_sinh_ngau_nhien.integers(0, 60))
            cv2.line(ra, p0, p1, (mau, mau, mau), 1)
    return ra


def chinh():
    bo_phan_tich = argparse.ArgumentParser(description="Chuan bi dataset phuc hoi khuon mat (GT/LQ pairs)")
    bo_phan_tich.add_argument("--input", required=True, help="Thu muc anh nguon (GT sach)")
    bo_phan_tich.add_argument("--output", default=str(DAU_RA_MAC_DINH), help="Thu muc xuat dataset", dest="dau_ra")
    bo_phan_tich.add_argument("--size", type=int, default=512, help="Kich thuoc crop khuon mat")
    bo_phan_tich.add_argument("--val-ratio", type=float, default=0.1, help="Ti le tap validation", dest="ti_le_kiem_dinh")
    bo_phan_tich.add_argument("--variants", type=int, default=1, help="So ban LQ sinh tu moi GT")
    bo_phan_tich.add_argument("--seed", type=int, default=42)
    bo_phan_tich.add_argument("--no-detect", action="store_true", help="Khong detect mat, chi center-crop/resize", dest="phat_hien_khong")
    tham_so = bo_phan_tich.parse_args()

    bo_sinh_ngau_nhien = np.random.default_rng(tham_so.seed)
    random.seed(tham_so.seed)
    thu_muc_dau_vao = Path(tham_so.input)
    thu_muc_dau_ra = Path(tham_so.dau_ra)
    if not thu_muc_dau_vao.is_dir():
        raise SystemExit(f"Khong tim thay thu muc: {thu_muc_dau_vao}")

    cac_anh = cac_anh_danh_sach(thu_muc_dau_vao)
    if not cac_anh:
        raise SystemExit("Khong tim thay anh dau vao")

    random.shuffle(cac_anh)
    chia = int(len(cac_anh) * (1 - tham_so.ti_le_kiem_dinh))
    cac_chia = {"train": cac_anh[:chia], "val": cac_anh[chia:]}

    cac_hang_manifest = []
    for chia_ten, cac_duong_dan in cac_chia.items():
        thu_muc_chuan = thu_muc_dau_ra / chia_ten / "gt"
        thu_muc_chat_luong_thap = thu_muc_dau_ra / chia_ten / "lq"
        thu_muc_chuan.mkdir(parents=True, exist_ok=True)
        thu_muc_chat_luong_thap.mkdir(parents=True, exist_ok=True)
        for i, duong_dan in enumerate(cac_duong_dan):
            hinh_anh = cv2.imdecode(np.fromfile(str(duong_dan), dtype=np.uint8), cv2.IMREAD_COLOR)
            if hinh_anh is None:
                continue
            if tham_so.phat_hien_khong:
                h, w = hinh_anh.shape[:2]
                canh = min(h, w)
                y0 = (h - canh) // 2
                x0 = (w - canh) // 2
                mat = cv2.resize(hinh_anh[y0:y0+canh, x0:x0+canh], (tham_so.size, tham_so.size), interpolation=cv2.INTER_AREA)
                da_phat_hien = False
            else:
                mat, da_phat_hien = phat_hien_cat_mat(hinh_anh, tham_so.size)
            co_so = f"{chia_ten}_{i:05d}"
            duong_dan_chuan = thu_muc_chuan / f"{co_so}.png"
            cv2.imencode(".png", mat)[1].tofile(str(duong_dan_chuan))
            for v in range(tham_so.variants):
                chat_luong_thap = lam_suy_giam(mat.copy(), bo_sinh_ngau_nhien)
                ten_chat_luong_thap = f"{co_so}_v{v}.png"
                duong_dan_chat_luong_thap = thu_muc_chat_luong_thap / ten_chat_luong_thap
                cv2.imencode(".png", chat_luong_thap)[1].tofile(str(duong_dan_chat_luong_thap))
                cac_hang_manifest.append({
                    "split": chia_ten,
                    "source": str(duong_dan),
                    "gt": str(duong_dan_chuan.relative_to(thu_muc_dau_ra)),
                    "lq": str(duong_dan_chat_luong_thap.relative_to(thu_muc_dau_ra)),
                    "face_detected": da_phat_hien,
                })

    thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)
    duong_dan_manifest = thu_muc_dau_ra / "manifest.csv"
    with duong_dan_manifest.open("w", newline="", encoding="utf-8") as f:
        bo_ghi = csv.DictWriter(f, fieldnames=["split", "source", "gt", "lq", "face_detected"])
        bo_ghi.writeheader()
        bo_ghi.writerows(cac_hang_manifest)

    meta = {
        "input": str(thu_muc_dau_vao),
        "count_images": len(cac_anh),
        "splits": {k: len(v) for k, v in cac_chia.items()},
        "pairs": len(cac_hang_manifest),
        "size": tham_so.size,
        "variants": tham_so.variants,
        "seed": tham_so.seed,
    }
    (thu_muc_dau_ra / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Da tao {len(cac_hang_manifest)} cap GT/LQ tai {thu_muc_dau_ra}")
    print(f"Manifest: {duong_dan_manifest}")


if __name__ == "__main__":
    chinh()
