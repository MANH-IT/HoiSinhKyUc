import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cli_common import add_processing_args, config_from_args
from src.batch import collect_images, process_batch, write_report


def build_parser():
    parser = argparse.ArgumentParser(
        description="Phuc che hang loat anh va xuat ban in",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Thu muc hoac mot file anh goc",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Thu muc chua anh ket qua",
    )
    parser.add_argument(
        "--format",
        choices=["png", "tif", "jpg"],
        default="png",
        help="Dinh dang xuat (png/tif cho in an)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI nhung vao file (mac dinh 300)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Quet ca thu muc con",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Bo qua anh da co ket qua",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Chi xu ly N anh dau tien (0 = tat ca)",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Duong dan bao cao JSON (mac dinh <output>/report.json)",
    )
    parser.add_argument(
        "--icc-profile",
        default=None,
        help='Profile mau de nhung: "srgb" hoac duong dan .icc/.icm',
    )
    parser.add_argument(
        "--write-metadata",
        action="store_true",
        help="Ghi sidecar JSON cho tung anh",
    )
    parser.add_argument(
        "--metadata-status",
        choices=["draft", "reviewed", "approved"],
        default="draft",
        help="Trang thai kiem duyet ghi vao metadata",
    )
    add_processing_args(parser)
    return parser


def _print_progress(index, total, entry):
    status = entry["status"]
    marker = {
        "ok": "OK",
        "skipped": "BO QUA",
        "error": "LOI",
    }.get(status, status)
    name = Path(entry["input"]).name
    line = f"[{index}/{total}] {marker}: {name}"
    if status == "error":
        line += f" - {entry['error']}"
    print(line)


def main(argv=None):
    args = build_parser().parse_args(argv)

    input_path = Path(args.input)
    output_dir = Path(args.output)
    try:
        images = collect_images(input_path, recursive=args.recursive)
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    if args.limit and args.limit > 0:
        images = images[: args.limit]

    if not images:
        print("Khong tim thay anh nao de xu ly.", file=sys.stderr)
        return 1

    config = config_from_args(args)
    input_root = input_path if input_path.is_dir() else input_path.parent

    results = process_batch(
        images,
        output_dir,
        config,
        fmt=args.format,
        dpi=args.dpi,
        icc_profile=args.icc_profile,
        input_root=input_root,
        skip_existing=args.skip_existing,
        write_metadata=args.write_metadata,
        metadata_status=args.metadata_status,
        on_progress=_print_progress,
    )

    report_path = (
        Path(args.report)
        if args.report
        else output_dir / "report.json"
    )
    report = write_report(results, report_path)

    print("-" * 50)
    print(
        f"Tong: {report['count']} | OK: {report['ok']} | "
        f"Loi: {report['failed']} | Bo qua: {report['skipped']}"
    )
    print(f"Bao cao: {report_path}")
    return 0 if report["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
