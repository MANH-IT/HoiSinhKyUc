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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
API = "https://huggingface.co/api/datasets"
RESOLVE = "https://huggingface.co/datasets"

DEFAULT_DATASET = "pouya-haghi/celeba-hq-1k"

PRESETS = {
    "celeba-hq-1k": "pouya-haghi/celeba-hq-1k",
    "celeba-hq-1.5k": "PhilSad/celeba-hq-1.5k",
    "celeba-hq-256": "korexyz/celeba-hq-256x256",
    "ffhq-256": "merkol/ffhq-256",
}


def _headers():
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def list_parquet_files(dataset):
    url = f"{API}/{dataset}/tree/main/data"
    response = requests.get(url, headers=_headers(), timeout=30)
    response.raise_for_status()
    files = [item["path"] for item in response.json() if item.get("type") == "file"]
    files = [f for f in files if f.endswith(".parquet")]
    if not files:
        raise SystemExit(f"Khong tim thay file parquet trong dataset: {dataset}")
    return sorted(files)


def download(url, dest, retries=3):
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=_headers(), stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with dest.open("wb") as f:
                    done = 0
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = done * 100 / total
                            sys.stdout.write(f"\r  {dest.name}: {pct:5.1f}% ({done/1e6:.0f}/{total/1e6:.0f} MB)")
                            sys.stdout.flush()
            sys.stdout.write("\n")
            return dest
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"\n  Loi tai ({exc}); thu lai {attempt}/{retries}...")
            time.sleep(2 * attempt)
    return dest


def image_bytes(value):
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("bytes")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, np.ndarray):
        return None
    return None


def find_image_column(table):
    for name in table.column_names:
        field = table.schema.field(name)
        t = field.type
        if str(t) == "binary":
            return name
        if hasattr(t, "field") and any(f.name == "bytes" for f in t):
            return name
    return None


def extract_images(parquet_path, output_dir, limit, resize, fmt, start_index):
    table = pq.read_table(parquet_path)
    column = find_image_column(table)
    if column is None:
        raise SystemExit(f"Khong tim thay cot anh trong {parquet_path.name}")
    values = table.column(column).to_pylist()
    saved = 0
    for value in values:
        if limit and start_index + saved >= limit:
            break
        raw = image_bytes(value)
        if not raw:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as img:
                img = img.convert("RGB")
                if resize > 0:
                    img = img.resize((resize, resize), Image.LANCZOS)
                name = f"{start_index + saved:06d}.{fmt}"
                img.save(output_dir / name, format=fmt.upper(), quality=95)
                saved += 1
        except Exception:
            continue
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Tai subset dataset khuon mat cong khai tu HuggingFace de thu nghiem",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"ID tren HuggingFace hoac preset: {', '.join(PRESETS)}",
    )
    parser.add_argument("--limit", type=int, default=200, help="So anh toi da (0 = khong gioi han)")
    parser.add_argument("--output", default=None, help="Thu muc luu anh")
    parser.add_argument("--resize", type=int, default=0, help="Resize ve kich thuoc vuong (0 = giu nguyen)")
    parser.add_argument("--format", choices=["png", "jpg"], default="png")
    parser.add_argument("--keep-parquet", action="store_true", help="Giu lai file parquet da tai")
    args = parser.parse_args()

    dataset = PRESETS.get(args.dataset, args.dataset)
    slug = dataset.replace("/", "__")
    output_dir = Path(args.output) if args.output else PROJECT_ROOT / "data" / "raw" / "public" / slug
    cache_dir = output_dir / ".cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {dataset}")
    print(f"Output:  {output_dir}")
    files = list_parquet_files(dataset)
    print(f"Parquet: {len(files)} file")

    saved_total = 0
    for path in files:
        if args.limit and saved_total >= args.limit:
            break
        if path.startswith("data/validation") and saved_total > 0 and args.limit:
            continue
        dest = cache_dir / Path(path).name
        if not dest.exists():
            print(f"Tai {path} ...")
            download(f"{RESOLVE}/{dataset}/resolve/main/{path}", dest)
        saved = extract_images(dest, output_dir, args.limit, args.resize, args.format, saved_total)
        saved_total += saved
        print(f"  -> {saved} anh (tong {saved_total})")
        if not args.keep_parquet:
            dest.unlink(missing_ok=True)

    manifest = {
        "dataset": dataset,
        "source": f"https://huggingface.co/datasets/{dataset}",
        "count": saved_total,
        "resize": args.resize,
        "format": args.format,
        "note": "Dataset cong khai chi de thu nghiem; kiem tra license truoc khi dung thuong mai.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDa luu {saved_total} anh tai {output_dir}")
    print(f"Manifest: {output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
