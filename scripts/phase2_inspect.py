import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.datasets.visualization import build_inspection_sheets


def main():
    parser = argparse.ArgumentParser(
        description="Xuat anh so sanh clean/degraded/mask de kiem tra truc quan."
    )
    parser.add_argument("--output-root", default="research_data")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    paths = build_inspection_sheets(args.output_root, limit=args.limit)
    if not paths:
        print("Khong co sample de hien thi")
        return
    print(f"Da xuat {len(paths)} comparison sheet")
    for path in paths[:10]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
