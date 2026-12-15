import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

GOC_DU_AN = Path(__file__).resolve().parents[1]
duong_dan_sys = str(GOC_DU_AN)
import sys
sys.path.insert(0, duong_dan_sys)

from ma_nguon.va_anh import phat_hien_cac_khuyet_diem, cac_chi_so_do_phan_doan


def tai_manifest(thu_muc_goc):
    thu_muc_goc = Path(thu_muc_goc)
    duong_dan_manifest = thu_muc_goc / "manifest.json"
    if duong_dan_manifest.exists():
        return thu_muc_goc, json.loads(duong_dan_manifest.read_text(encoding="utf-8"))
    return thu_muc_goc, None


def danh_gia_cau_hinh(thu_muc_goc, manifest, cau_hinh, gian_no=0):
    if manifest is None:
        cac_anh = sorted((thu_muc_goc / "images").glob("*.png"))
        cac_cap = [(p, thu_muc_goc / "masks" / (p.stem + "_mask.png")) for p in cac_anh]
    else:
        cac_cap = [
            (thu_muc_goc / phan_tu["image"], thu_muc_goc / phan_tu["mask"]) for phan_tu in manifest
        ]

    cac_chi_so_do = []
    for duong_dan_anh, duong_dan_mat_na in cac_cap:
        anh = cv2.imread(str(duong_dan_anh))
        that = cv2.imread(str(duong_dan_mat_na), cv2.IMREAD_GRAYSCALE)
        if anh is None or that is None:
            continue
        cac_tham_so = dict(cau_hinh["params"])
        cac_tham_so["gian_no"] = gian_no
        du_doan = phat_hien_cac_khuyet_diem(anh, **cac_tham_so)
        m = cac_chi_so_do_phan_doan(du_doan, that)
        cac_chi_so_do.append(m)

    if not cac_chi_so_do:
        return None
    cac_khoa = ("precision", "recall", "f1", "iou", "tp", "fp", "fn")
    return {
        "config": cau_hinh["name"],
        "images": len(cac_chi_so_do),
        **{
            khoa: float(np.mean([phan_tu[khoa] for phan_tu in cac_chi_so_do]))
            for khoa in cac_khoa
        },
    }


def tao_lop_phu(anh, ket_qua_du_doan, that):
    chieu_cao, chieu_rong = anh.shape[:2]
    lop_phu = anh.copy()
    du_doan = ket_qua_du_doan > 0
    dung = that > 0
    tp = du_doan & dung
    fp = du_doan & ~dung
    ham = ~du_doan & dung

    lop_mang_mau = np.zeros((chieu_cao, chieu_rong, 3), dtype=np.uint8)
    lop_mang_mau[tp] = (0, 180, 0)
    lop_mang_mau[fp] = (0, 0, 220)
    lop_mang_mau[ham] = (220, 120, 0)
    return cv2.addWeighted(lop_phu, 0.65, lop_mang_mau, 0.35, 0)


def luu_hinh_minh_hoa(thu_muc_goc, manifest, thu_muc_dau_ra, cau_hinh):
    thu_muc_dau_ra = Path(thu_muc_dau_ra)
    thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        duong_dan_anh = sorted((thu_muc_goc / "images").glob("*.png"))[0]
        duong_dan_mat_na = thu_muc_goc / "masks" / (duong_dan_anh.stem + "_mask.png")
    else:
        duong_dan_anh = thu_muc_goc / manifest[0]["image"]
        duong_dan_mat_na = thu_muc_goc / manifest[0]["mask"]

    anh = cv2.imread(str(duong_dan_anh))
    that = cv2.imread(str(duong_dan_mat_na), cv2.IMREAD_GRAYSCALE)
    cac_tham_so = dict(cau_hinh["params"])
    cac_tham_so["gian_no"] = 0
    du_doan = phat_hien_cac_khuyet_diem(anh, **cac_tham_so)

    cv2.imwrite(str(thu_muc_dau_ra / "original.png"), anh)
    cv2.imwrite(str(thu_muc_dau_ra / "ground_truth.png"), that)
    cv2.imwrite(str(thu_muc_dau_ra / "predicted.png"), du_doan)
    cv2.imwrite(str(thu_muc_dau_ra / "overlay.png"), tao_lop_phu(anh, du_doan, that))

    ban_do_fp = np.where((du_doan > 0) & (that == 0), 255, 0).astype(np.uint8)
    ban_do_ham = np.where((du_doan == 0) & (that > 0), 255, 0).astype(np.uint8)
    cv2.imwrite(str(thu_muc_dau_ra / "false_positive.png"), ban_do_fp)
    cv2.imwrite(str(thu_muc_dau_ra / "false_negative.png"), ban_do_ham)


def luu_truc_quan_chan_dung(thu_muc_dau_ra, cau_hinh):
    thu_muc_dau_ra = Path(thu_muc_dau_ra)
    thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)
    chan_dung = GOC_DU_AN / "data" / "input" / "phandinhgiot.jpg"
    if not chan_dung.exists():
        return
    anh = cv2.imread(str(chan_dung))
    cac_tham_so = dict(cau_hinh["params"])
    cac_tham_so["gian_no"] = 1
    du_doan = phat_hien_cac_khuyet_diem(anh, **cac_tham_so)
    lop_phu = anh.copy()
    bgr_mat_na = cv2.cvtColor(du_doan, cv2.COLOR_GRAY2BGR)
    lop_phu = cv2.addWeighted(lop_phu, 0.7, bgr_mat_na, 0.3, 0)
    cv2.imwrite(str(thu_muc_dau_ra / "portrait_original.png"), anh)
    cv2.imwrite(str(thu_muc_dau_ra / "portrait_predicted_mask.png"), du_doan)
    cv2.imwrite(str(thu_muc_dau_ra / "portrait_overlay.png"), lop_phu)


def chinh():
    bo_phan_tich = argparse.ArgumentParser(description="Benchmark defect detection")
    bo_phan_tich.add_argument("--dataset", default="data/synthetic_defects", dest="bo_du_lieu")
    bo_phan_tich.add_argument("--output", default="data/output/defect_experiments", dest="dau_ra")
    tham_so = bo_phan_tich.parse_args()

    thu_muc_goc, manifest = tai_manifest(tham_so.bo_du_lieu)
    dau_ra = Path(tham_so.dau_ra)
    dau_ra.mkdir(parents=True, exist_ok=True)

    cac_cau_hinh = [
        {
            "name": "GĐ3 baseline (adaptive fixed, permissive shape)",
            "params": {
                "nguong_toi": 35,
                "nguong_sang": 235,
                "thich_nghi": True,
                "tuong_phan_cuc_bo": False,
                "bao_gom_cac_vet_xuoc": True,
                "nguong_vet_xuoc": 12,
                "dien_tich_toi_thieu": 8,
                "dien_tich_toi_da": None,
                "do_nhay": 1.0,
                "ti_le_khung_toi_thieu": 1.0,
                "do_dac_bui": 0.0,
                "ti_le_dien_tich_tu_nhien": 1.0,
                "k_tuong_phan": 2.5,
            },
        },
        {
            "name": "GĐ3.5 balanced (robust local std, strict shape)",
            "params": {
                "nguong_toi": 35,
                "nguong_sang": 235,
                "thich_nghi": True,
                "tuong_phan_cuc_bo": True,
                "bao_gom_cac_vet_xuoc": True,
                "nguong_vet_xuoc": 24,
                "dien_tich_toi_thieu": 5,
                "dien_tich_toi_da": None,
                "do_nhay": 1.0,
                "ti_le_khung_toi_thieu": 2.0,
                "do_dac_bui": 0.4,
                "ti_le_dien_tich_tu_nhien": 0.02,
                "k_tuong_phan": 2.5,
            },
        },
        {
            "name": "Ablation: no adaptive threshold",
            "params": {
                "nguong_toi": 35,
                "nguong_sang": 235,
                "thich_nghi": False,
                "tuong_phan_cuc_bo": False,
                "bao_gom_cac_vet_xuoc": True,
                "nguong_vet_xuoc": 24,
                "dien_tich_toi_thieu": 5,
                "dien_tich_toi_da": None,
                "do_nhay": 1.0,
                "ti_le_khung_toi_thieu": 2.0,
                "do_dac_bui": 0.4,
                "ti_le_dien_tich_tu_nhien": 0.02,
                "k_tuong_phan": 2.5,
            },
        },
        {
            "name": "Ablation: no black-hat",
            "params": {
                "nguong_toi": 35,
                "nguong_sang": 235,
                "thich_nghi": True,
                "tuong_phan_cuc_bo": True,
                "bao_gom_cac_vet_xuoc": False,
                "nguong_vet_xuoc": 24,
                "dien_tich_toi_thieu": 5,
                "dien_tich_toi_da": None,
                "do_nhay": 1.0,
                "ti_le_khung_toi_thieu": 2.0,
                "do_dac_bui": 0.4,
                "ti_le_dien_tich_tu_nhien": 0.02,
                "k_tuong_phan": 2.5,
            },
        },
        {
            "name": "Ablation: no local-contrast gating",
            "params": {
                "nguong_toi": 35,
                "nguong_sang": 235,
                "thich_nghi": True,
                "tuong_phan_cuc_bo": False,
                "bao_gom_cac_vet_xuoc": True,
                "nguong_vet_xuoc": 24,
                "dien_tich_toi_thieu": 5,
                "dien_tich_toi_da": None,
                "do_nhay": 1.0,
                "ti_le_khung_toi_thieu": 2.0,
                "do_dac_bui": 0.4,
                "ti_le_dien_tich_tu_nhien": 0.02,
                "k_tuong_phan": 2.5,
            },
        },
        {
            "name": "Ablation: permissive shape filter",
            "params": {
                "nguong_toi": 35,
                "nguong_sang": 235,
                "thich_nghi": True,
                "tuong_phan_cuc_bo": True,
                "bao_gom_cac_vet_xuoc": True,
                "nguong_vet_xuoc": 24,
                "dien_tich_toi_thieu": 5,
                "dien_tich_toi_da": None,
                "do_nhay": 1.0,
                "ti_le_khung_toi_thieu": 1.0,
                "do_dac_bui": 0.0,
                "ti_le_dien_tich_tu_nhien": 1.0,
                "k_tuong_phan": 2.5,
            },
        },
    ]

    cac_hang = []
    for cau_hinh in cac_cau_hinh:
        # Evaluate without dilation for detection quality.
        hang = danh_gia_cau_hinh(thu_muc_goc, manifest, cau_hinh, gian_no=0)
        if hang is not None:
            cac_hang.append(hang)

    # Dilation study for balanced config.
    can_bang = cac_cau_hinh[1]
    cac_hang_gian_no = []
    for phep_gian_no in (0, 1, 2, 3):
        hang = danh_gia_cau_hinh(thu_muc_goc, manifest, can_bang, gian_no=phep_gian_no)
        if hang is not None:
            hang = dict(hang)
            hang["config"] = f"{can_bang['name']} (dilate={phep_gian_no})"
            cac_hang_gian_no.append(hang)

    duong_dan_csv = dau_ra / "metrics.csv"
    with duong_dan_csv.open("w", encoding="utf-8", newline="") as xu_ly:
        ten_cot = [
            "config",
            "images",
            "precision",
            "recall",
            "f1",
            "iou",
            "tp",
            "fp",
            "fn",
        ]
        bo_ghi = csv.DictWriter(xu_ly, fieldnames=ten_cot)
        bo_ghi.writeheader()
        for hang in cac_hang + cac_hang_gian_no:
            bo_ghi.writerow({khoa: hang.get(khoa) for khoa in ten_cot})

    luu_hinh_minh_hoa(thu_muc_goc, manifest, dau_ra / "visuals", can_bang)
    luu_truc_quan_chan_dung(dau_ra / "visuals", can_bang)

    # Markdown summary.
    cac_dong = [
        "# GĐ3.5 - Thử nghiệm phát hiện khuyết điểm",
        "",
        f"Dataset: `{tham_so.bo_du_lieu}`",
        f"Số ảnh: {cac_hang[0]['images'] if cac_hang else 0}",
        "",
        "## Bảng kết quả (dilate=0)",
        "",
        "| Cấu hình | Precision | Recall | F1 | IoU | TP | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for hang in cac_hang:
        cac_dong.append(
            "| {config} | {precision:.3f} | {recall:.3f} | {f1:.3f} | "
            "{iou:.3f} | {tp:.1f} | {fp:.1f} | {fn:.1f} |".format(**hang)
        )

    cac_dong.extend(
        [
            "",
            "## Nghiên cứu dilation (cấu hình cân bằng)",
            "",
            "| Cấu hình | Precision | Recall | F1 | IoU |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for hang in cac_hang_gian_no:
        cac_dong.append(
            "| {config} | {precision:.3f} | {recall:.3f} | {f1:.3f} | "
            "{iou:.3f} |".format(**hang)
        )

    cac_dong.extend(
        [
            "",
            "## Ảnh trực quan",
            "",
            "Thư mục `visuals/` chứa:",
            "- `original.png`",
            "- `ground_truth.png`",
            "- `predicted.png`",
            "- `overlay.png` (TP xanh, FP đỏ, FN cam)",
            "- `false_positive.png`",
            "- `false_negative.png`",
            "- `portrait_original.png`, `portrait_predicted_mask.png`, `portrait_overlay.png`",
            "",
            "## Ghi chú",
            "",
            "- Kết quả chỉ trên dữ liệu tổng hợp; ảnh thực tế cần kiểm tra thủ công.",
            "- Confidence map là heuristic, không phải xác suất hiệu chuẩn.",
            "- Dilation tăng recall/coverage nhưng tăng false positive; mặc định production "
            "giữ dilate=2 để vá đủ vùng, trong khi đánh giá chất lượng dùng dilate=0.",
        ]
    )
    (dau_ra / "summary.md").write_text("\n".join(cac_dong) + "\n", encoding="utf-8")

    print(f"Da luu ket qua tai {dau_ra}")
    print(f"CSV: {duong_dan_csv}")
    print(f"Tom tat: {dau_ra / 'summary.md'}")


if __name__ == "__main__":
    chinh()
