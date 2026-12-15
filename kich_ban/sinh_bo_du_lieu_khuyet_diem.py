import argparse
import json
from pathlib import Path

import cv2
import numpy as np

GOC_DU_AN = Path(__file__).resolve().parents[1]
THU_MUC_DAU_RA = GOC_DU_AN / "data" / "synthetic_defects"


def tao_mau(chi_so, hat_giong):
    bo_sinh_ngau_nhien = np.random.default_rng(hat_giong + chi_so)
    kich_thuoc = (128, 128)
    co_so = bo_sinh_ngau_nhien.integers(90, 170, size=kich_thuoc + (3,), dtype=np.uint8)
    co_so = cv2.GaussianBlur(co_so, (0, 0), 2.0)

    anh = co_so.copy()
    mat_na = np.zeros(kich_thuoc, dtype=np.uint8)

    # Scratches: thin dark lines.
    for _ in range(bo_sinh_ngau_nhien.integers(1, 4)):
        x0 = int(bo_sinh_ngau_nhien.integers(8, kich_thuoc[1] - 8))
        y0 = int(bo_sinh_ngau_nhien.integers(8, kich_thuoc[0] - 8))
        x1 = int(np.clip(x0 + bo_sinh_ngau_nhien.integers(-60, 61), 0, kich_thuoc[1] - 1))
        y1 = int(np.clip(y0 + bo_sinh_ngau_nhien.integers(-20, 21), 0, kich_thuoc[0] - 1))
        cv2.line(anh, (x0, y0), (x1, y1), (25, 25, 25), 1)
        cv2.line(mat_na, (x0, y0), (x1, y1), 255, 1)

    # Dust spots.
    for _ in range(bo_sinh_ngau_nhien.integers(2, 6)):
        tam = (int(bo_sinh_ngau_nhien.integers(8, kich_thuoc[1] - 8)), int(bo_sinh_ngau_nhien.integers(8, kich_thuoc[0] - 8)))
        ban_kinh = int(bo_sinh_ngau_nhien.integers(1, 4))
        mau = 245 if bo_sinh_ngau_nhien.random() > 0.5 else 20
        cv2.circle(anh, tam, ban_kinh, (mau, mau, mau), -1)
        cv2.circle(mat_na, tam, ban_kinh, 255, -1)

    # Natural dark region (not in ground truth).
    tam = (int(bo_sinh_ngau_nhien.integers(40, kich_thuoc[1] - 40)), int(bo_sinh_ngau_nhien.integers(40, kich_thuoc[0] - 40)))
    cv2.ellipse(
        anh,
        tam,
        (int(bo_sinh_ngau_nhien.integers(10, 22)), int(bo_sinh_ngau_nhien.integers(8, 16))),
        int(bo_sinh_ngau_nhien.integers(0, 180)),
        0,
        360,
        (55, 55, 55),
        -1,
    )

    return anh, mat_na


def chinh():
    bo_phan_tich = argparse.ArgumentParser(description="Tao bo du lieu khuyet diem tong hop")
    bo_phan_tich.add_argument("--count", type=int, default=20)
    bo_phan_tich.add_argument("--seed", type=int, default=42)
    bo_phan_tich.add_argument("--output", default=str(THU_MUC_DAU_RA), dest="dau_ra")
    tham_so = bo_phan_tich.parse_args()

    dau_ra = Path(tham_so.dau_ra)
    thu_muc_anh = dau_ra / "images"
    thu_muc_mat_na = dau_ra / "masks"
    thu_muc_anh.mkdir(parents=True, exist_ok=True)
    thu_muc_mat_na.mkdir(parents=True, exist_ok=True)

    manifest = []
    for chi_so in range(tham_so.count):
        anh, mat_na = tao_mau(chi_so, tham_so.seed)
        ten_anh = f"defect_{chi_so:04d}.png"
        ten_mat_na = f"defect_{chi_so:04d}_mask.png"
        cv2.imwrite(str(thu_muc_anh / ten_anh), anh)
        cv2.imwrite(str(thu_muc_mat_na / ten_mat_na), mat_na)
        manifest.append(
            {
                "image": f"images/{ten_anh}",
                "mask": f"masks/{ten_mat_na}",
                "seed": tham_so.seed + chi_so,
            }
        )

    (dau_ra / "manifest.json").write_text(
        __import__("json").dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Da tao {tham_so.count} mau tai {dau_ra}")


if __name__ == "__main__":
    chinh()
