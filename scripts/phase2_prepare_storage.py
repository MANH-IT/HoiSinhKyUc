import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.datasets.config import STORAGE_DIRS, make_storage


def main():
    parser = argparse.ArgumentParser(
        description="Tao cau truc luu tru Phase 2 ma khong them du lieu."
    )
    parser.add_argument("--root", default="research_data")
    args = parser.parse_args()

    root = make_storage(args.root)
    print(f"Da chuan bi: {root}")
    for relative in STORAGE_DIRS:
        print(f"  {relative}")


if __name__ == "__main__":
    main()
