import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys_path = str(PROJECT_ROOT)
import sys
sys.path.insert(0, sys_path)

from src.inpainting import detect_defects, segmentation_metrics


def load_manifest(root):
    root = Path(root)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        return root, json.loads(manifest_path.read_text(encoding="utf-8"))
    return root, None


def evaluate_config(root, manifest, config, dilate=0):
    if manifest is None:
        images = sorted((root / "images").glob("*.png"))
        pairs = [(p, root / "masks" / (p.stem + "_mask.png")) for p in images]
    else:
        pairs = [
            (root / item["image"], root / item["mask"]) for item in manifest
        ]

    metrics = []
    for image_path, mask_path in pairs:
        image = cv2.imread(str(image_path))
        truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or truth is None:
            continue
        params = dict(config["params"])
        params["dilate"] = dilate
        pred = detect_defects(image, **params)
        m = segmentation_metrics(pred, truth)
        metrics.append(m)

    if not metrics:
        return None
    keys = ("precision", "recall", "f1", "iou", "tp", "fp", "fn")
    return {
        "config": config["name"],
        "images": len(metrics),
        **{
            key: float(np.mean([item[key] for item in metrics]))
            for key in keys
        },
    }


def make_overlay(image, prediction, truth):
    height, width = image.shape[:2]
    overlay = image.copy()
    pred = prediction > 0
    true = truth > 0
    tp = pred & true
    fp = pred & ~true
    fn = ~pred & true

    color_layer = np.zeros((height, width, 3), dtype=np.uint8)
    color_layer[tp] = (0, 180, 0)
    color_layer[fp] = (0, 0, 220)
    color_layer[fn] = (220, 120, 0)
    return cv2.addWeighted(overlay, 0.65, color_layer, 0.35, 0)


def save_visuals(root, manifest, output_dir, config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        image_path = sorted((root / "images").glob("*.png"))[0]
        mask_path = root / "masks" / (image_path.stem + "_mask.png")
    else:
        image_path = root / manifest[0]["image"]
        mask_path = root / manifest[0]["mask"]

    image = cv2.imread(str(image_path))
    truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    params = dict(config["params"])
    params["dilate"] = 0
    pred = detect_defects(image, **params)

    cv2.imwrite(str(output_dir / "original.png"), image)
    cv2.imwrite(str(output_dir / "ground_truth.png"), truth)
    cv2.imwrite(str(output_dir / "predicted.png"), pred)
    cv2.imwrite(str(output_dir / "overlay.png"), make_overlay(image, pred, truth))

    fp_map = np.where((pred > 0) & (truth == 0), 255, 0).astype(np.uint8)
    fn_map = np.where((pred == 0) & (truth > 0), 255, 0).astype(np.uint8)
    cv2.imwrite(str(output_dir / "false_positive.png"), fp_map)
    cv2.imwrite(str(output_dir / "false_negative.png"), fn_map)


def save_portrait_visual(output_dir, config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    portrait = PROJECT_ROOT / "data" / "input" / "phandinhgiot.jpg"
    if not portrait.exists():
        return
    image = cv2.imread(str(portrait))
    params = dict(config["params"])
    params["dilate"] = 1
    pred = detect_defects(image, **params)
    overlay = image.copy()
    mask_bgr = cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(overlay, 0.7, mask_bgr, 0.3, 0)
    cv2.imwrite(str(output_dir / "portrait_original.png"), image)
    cv2.imwrite(str(output_dir / "portrait_predicted_mask.png"), pred)
    cv2.imwrite(str(output_dir / "portrait_overlay.png"), overlay)


def main():
    parser = argparse.ArgumentParser(description="Benchmark defect detection")
    parser.add_argument("--dataset", default="data/synthetic_defects")
    parser.add_argument("--output", default="data/output/defect_experiments")
    args = parser.parse_args()

    root, manifest = load_manifest(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    configs = [
        {
            "name": "GĐ3 baseline (adaptive fixed, permissive shape)",
            "params": {
                "dark_threshold": 35,
                "light_threshold": 235,
                "adaptive": True,
                "local_contrast": False,
                "include_scratches": True,
                "scratch_threshold": 12,
                "min_area": 8,
                "max_area": None,
                "sensitivity": 1.0,
                "min_aspect": 1.0,
                "dust_extent": 0.0,
                "natural_area_ratio": 1.0,
                "contrast_k": 2.5,
            },
        },
        {
            "name": "GĐ3.5 balanced (robust local std, strict shape)",
            "params": {
                "dark_threshold": 35,
                "light_threshold": 235,
                "adaptive": True,
                "local_contrast": True,
                "include_scratches": True,
                "scratch_threshold": 24,
                "min_area": 5,
                "max_area": None,
                "sensitivity": 1.0,
                "min_aspect": 2.0,
                "dust_extent": 0.4,
                "natural_area_ratio": 0.02,
                "contrast_k": 2.5,
            },
        },
        {
            "name": "Ablation: no adaptive threshold",
            "params": {
                "dark_threshold": 35,
                "light_threshold": 235,
                "adaptive": False,
                "local_contrast": False,
                "include_scratches": True,
                "scratch_threshold": 24,
                "min_area": 5,
                "max_area": None,
                "sensitivity": 1.0,
                "min_aspect": 2.0,
                "dust_extent": 0.4,
                "natural_area_ratio": 0.02,
                "contrast_k": 2.5,
            },
        },
        {
            "name": "Ablation: no black-hat",
            "params": {
                "dark_threshold": 35,
                "light_threshold": 235,
                "adaptive": True,
                "local_contrast": True,
                "include_scratches": False,
                "scratch_threshold": 24,
                "min_area": 5,
                "max_area": None,
                "sensitivity": 1.0,
                "min_aspect": 2.0,
                "dust_extent": 0.4,
                "natural_area_ratio": 0.02,
                "contrast_k": 2.5,
            },
        },
        {
            "name": "Ablation: no local-contrast gating",
            "params": {
                "dark_threshold": 35,
                "light_threshold": 235,
                "adaptive": True,
                "local_contrast": False,
                "include_scratches": True,
                "scratch_threshold": 24,
                "min_area": 5,
                "max_area": None,
                "sensitivity": 1.0,
                "min_aspect": 2.0,
                "dust_extent": 0.4,
                "natural_area_ratio": 0.02,
                "contrast_k": 2.5,
            },
        },
        {
            "name": "Ablation: permissive shape filter",
            "params": {
                "dark_threshold": 35,
                "light_threshold": 235,
                "adaptive": True,
                "local_contrast": True,
                "include_scratches": True,
                "scratch_threshold": 24,
                "min_area": 5,
                "max_area": None,
                "sensitivity": 1.0,
                "min_aspect": 1.0,
                "dust_extent": 0.0,
                "natural_area_ratio": 1.0,
                "contrast_k": 2.5,
            },
        },
    ]

    rows = []
    for config in configs:
        # Evaluate without dilation for detection quality.
        row = evaluate_config(root, manifest, config, dilate=0)
        if row is not None:
            rows.append(row)

    # Dilation study for balanced config.
    balanced = configs[1]
    dilation_rows = []
    for dilation in (0, 1, 2, 3):
        row = evaluate_config(root, manifest, balanced, dilate=dilation)
        if row is not None:
            row = dict(row)
            row["config"] = f"{balanced['name']} (dilate={dilation})"
            dilation_rows.append(row)

    csv_path = output / "metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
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
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows + dilation_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    save_visuals(root, manifest, output / "visuals", balanced)
    save_portrait_visual(output / "visuals", balanced)

    # Markdown summary.
    lines = [
        "# GĐ3.5 - Thử nghiệm phát hiện khuyết điểm",
        "",
        f"Dataset: `{args.dataset}`",
        f"Số ảnh: {rows[0]['images'] if rows else 0}",
        "",
        "## Bảng kết quả (dilate=0)",
        "",
        "| Cấu hình | Precision | Recall | F1 | IoU | TP | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {config} | {precision:.3f} | {recall:.3f} | {f1:.3f} | "
            "{iou:.3f} | {tp:.1f} | {fp:.1f} | {fn:.1f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Nghiên cứu dilation (cấu hình cân bằng)",
            "",
            "| Cấu hình | Precision | Recall | F1 | IoU |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in dilation_rows:
        lines.append(
            "| {config} | {precision:.3f} | {recall:.3f} | {f1:.3f} | "
            "{iou:.3f} |".format(**row)
        )

    lines.extend(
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
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Da luu ket qua tai {output}")
    print(f"CSV: {csv_path}")
    print(f"Tom tat: {output / 'summary.md'}")


if __name__ == "__main__":
    main()
