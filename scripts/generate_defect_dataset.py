import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic_defects"


def make_sample(index, seed):
    rng = np.random.default_rng(seed + index)
    size = (128, 128)
    base = rng.integers(90, 170, size=size + (3,), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)

    image = base.copy()
    mask = np.zeros(size, dtype=np.uint8)

    # Scratches: thin dark lines.
    for _ in range(rng.integers(1, 4)):
        x0 = int(rng.integers(8, size[1] - 8))
        y0 = int(rng.integers(8, size[0] - 8))
        x1 = int(np.clip(x0 + rng.integers(-60, 61), 0, size[1] - 1))
        y1 = int(np.clip(y0 + rng.integers(-20, 21), 0, size[0] - 1))
        cv2.line(image, (x0, y0), (x1, y1), (25, 25, 25), 1)
        cv2.line(mask, (x0, y0), (x1, y1), 255, 1)

    # Dust spots.
    for _ in range(rng.integers(2, 6)):
        center = (int(rng.integers(8, size[1] - 8)), int(rng.integers(8, size[0] - 8)))
        radius = int(rng.integers(1, 4))
        color = 245 if rng.random() > 0.5 else 20
        cv2.circle(image, center, radius, (color, color, color), -1)
        cv2.circle(mask, center, radius, 255, -1)

    # Natural dark region (not in ground truth).
    center = (int(rng.integers(40, size[1] - 40)), int(rng.integers(40, size[0] - 40)))
    cv2.ellipse(
        image,
        center,
        (int(rng.integers(10, 22)), int(rng.integers(8, 16))),
        int(rng.integers(0, 180)),
        0,
        360,
        (55, 55, 55),
        -1,
    )

    return image, mask


def main():
    parser = argparse.ArgumentParser(description="Tao bo du lieu khuyet diem tong hop")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    output = Path(args.output)
    image_dir = output / "images"
    mask_dir = output / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for index in range(args.count):
        image, mask = make_sample(index, args.seed)
        image_name = f"defect_{index:04d}.png"
        mask_name = f"defect_{index:04d}_mask.png"
        cv2.imwrite(str(image_dir / image_name), image)
        cv2.imwrite(str(mask_dir / mask_name), mask)
        manifest.append(
            {
                "image": f"images/{image_name}",
                "mask": f"masks/{mask_name}",
                "seed": args.seed + index,
            }
        )

    (output / "manifest.json").write_text(
        __import__("json").dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Da tao {args.count} mau tai {output}")


if __name__ == "__main__":
    main()
