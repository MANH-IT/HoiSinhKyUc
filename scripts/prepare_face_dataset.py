import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "face_dataset"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(input_dir: Path):
    files = [p for p in sorted(input_dir.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    return files


def detect_face_crop(image, size: int, scale: float = 1.3):
    h, w = image.shape[:2]
    detected = False
    try:
        cascade_file = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(str(cascade_file))
        if not detector.empty():
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                cx, cy = x + fw / 2, y + fh / 2
                side = int(max(fw, fh) * scale)
                detected = True
            else:
                faces = ()
        else:
            faces = ()
    except Exception:
        faces = ()
    if not detected:
        cx, cy = w / 2, h / 2
        side = int(min(w, h) * 0.9)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1 = x0 + side
    y1 = y0 + side
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    if any([pad_l, pad_t, pad_r, pad_b]):
        image = cv2.copyMakeBorder(image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        x0 += pad_l
        x1 += pad_l
        y0 += pad_t
        y1 += pad_t
    crop = image[y0:y1, x0:x1]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return crop, detected


def degrade(image, rng: np.random.Generator):
    out = image.astype(np.float32)
    # blur
    if rng.random() < 0.8:
        k = int(rng.choice([3, 5, 7]))
        if rng.random() < 0.5:
            out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.5, 2.0))
        else:
            out = cv2.blur(out, (k, k))
    # downscale-upscale
    if rng.random() < 0.7:
        h, w = out.shape[:2]
        scale = rng.uniform(0.25, 0.7)
        small = cv2.resize(out, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    # noise
    if rng.random() < 0.7:
        sigma = rng.uniform(3, 20)
        noise = rng.normal(0, sigma, out.shape).astype(np.float32)
        out = out + noise
    # contrast/brightness
    if rng.random() < 0.5:
        alpha = rng.uniform(0.7, 1.3)
        beta = rng.uniform(-20, 20)
        out = out * alpha + beta
    out = np.clip(out, 0, 255).astype(np.uint8)
    # jpeg artifacts
    if rng.random() < 0.8:
        quality = int(rng.integers(30, 85))
        _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    # random scratches/dots
    if rng.random() < 0.3:
        h, w = out.shape[:2]
        for _ in range(int(rng.integers(1, 4))):
            p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            color = int(rng.integers(0, 60))
            cv2.line(out, p0, p1, (color, color, color), 1)
    return out


def main():
    parser = argparse.ArgumentParser(description="Chuan bi dataset phuc hoi khuon mat (GT/LQ pairs)")
    parser.add_argument("--input", required=True, help="Thu muc anh nguon (GT sach)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Thu muc xuat dataset")
    parser.add_argument("--size", type=int, default=512, help="Kich thuoc crop khuon mat")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Ti le tap validation")
    parser.add_argument("--variants", type=int, default=1, help="So ban LQ sinh tu moi GT")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-detect", action="store_true", help="Khong detect mat, chi center-crop/resize")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.is_dir():
        raise SystemExit(f"Khong tim thay thu muc: {input_dir}")

    images = list_images(input_dir)
    if not images:
        raise SystemExit("Khong tim thay anh dau vao")

    random.shuffle(images)
    split = int(len(images) * (1 - args.val_ratio))
    splits = {"train": images[:split], "val": images[split:]}

    manifest_rows = []
    for split_name, paths in splits.items():
        gt_dir = output_dir / split_name / "gt"
        lq_dir = output_dir / split_name / "lq"
        gt_dir.mkdir(parents=True, exist_ok=True)
        lq_dir.mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(paths):
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if args.no_detect:
                h, w = img.shape[:2]
                side = min(h, w)
                y0 = (h - side) // 2
                x0 = (w - side) // 2
                face = cv2.resize(img[y0:y0+side, x0:x0+side], (args.size, args.size), interpolation=cv2.INTER_AREA)
                detected = False
            else:
                face, detected = detect_face_crop(img, args.size)
            base = f"{split_name}_{i:05d}"
            gt_path = gt_dir / f"{base}.png"
            cv2.imencode(".png", face)[1].tofile(str(gt_path))
            for v in range(args.variants):
                lq = degrade(face.copy(), rng)
                lq_name = f"{base}_v{v}.png"
                lq_path = lq_dir / lq_name
                cv2.imencode(".png", lq)[1].tofile(str(lq_path))
                manifest_rows.append({
                    "split": split_name,
                    "source": str(path),
                    "gt": str(gt_path.relative_to(output_dir)),
                    "lq": str(lq_path.relative_to(output_dir)),
                    "face_detected": detected,
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "source", "gt", "lq", "face_detected"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    meta = {
        "input": str(input_dir),
        "count_images": len(images),
        "splits": {k: len(v) for k, v in splits.items()},
        "pairs": len(manifest_rows),
        "size": args.size,
        "variants": args.variants,
        "seed": args.seed,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Da tao {len(manifest_rows)} cap GT/LQ tai {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
