import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.metadata import (
    STATUS_APPROVED,
    STATUS_DRAFT,
    STATUS_REVIEWED,
    list_pending,
    read_sidecar,
    update_status,
    verify_source,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Xem va cap nhat metadata/kiem duyet anh phuc che",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    show = subparsers.add_parser("show", help="Hien metadata cua mot anh")
    show.add_argument("image", help="Duong dan anh ket qua")

    verify = subparsers.add_parser(
        "verify",
        help="Kiem tra anh goc co khop hash trong metadata",
    )
    verify.add_argument("image", help="Duong dan anh ket qua")
    verify.add_argument("--source", required=True, help="Anh goc")

    approve = subparsers.add_parser(
        "approve",
        help="Danh dau anh da kiem duyet",
    )
    approve.add_argument("image", help="Duong dan anh ket qua")
    approve.add_argument(
        "--status",
        choices=[STATUS_DRAFT, STATUS_REVIEWED, STATUS_APPROVED],
        default=STATUS_APPROVED,
    )
    approve.add_argument("--reviewer", default=None)
    approve.add_argument("--notes", default=None)

    pending = subparsers.add_parser(
        "pending",
        help="Liet ke anh chua duyet trong thu muc",
    )
    pending.add_argument("directory", help="Thu muc chua anh ket qua")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.command == "show":
        record = read_sidecar(args.image)
        if record is None:
            print("Khong co metadata.", file=sys.stderr)
            return 1
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return 0

    if args.command == "verify":
        record = read_sidecar(args.image)
        if record is None:
            print("Khong co metadata.", file=sys.stderr)
            return 1
        ok = verify_source(record, args.source)
        print("KHOP" if ok else "KHONG KHOP")
        return 0 if ok else 1

    if args.command == "approve":
        try:
            update_status(
                args.image,
                args.status,
                reviewer=args.reviewer,
                notes=args.notes,
            )
        except Exception as exc:
            print(f"Loi: {exc}", file=sys.stderr)
            return 1
        print(f"Da cap nhat: {args.image} -> {args.status}")
        return 0

    if args.command == "pending":
        items = list_pending(args.directory)
        if not items:
            print("Khong co anh nao cho duyet.")
            return 0
        for image, status in items:
            print(f"{status}: {image}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
