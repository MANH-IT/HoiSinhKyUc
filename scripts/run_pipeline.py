import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cli_common import add_processing_args, config_from_args
from src.pipeline import restore_image


def build_parser():
    parser = argparse.ArgumentParser(
        description="Phuc che di anh liet si / chien si",
    )
    parser.add_argument("--input", required=True, help="Duong dan anh goc")
    parser.add_argument("--output", required=True, help="Duong dan anh ket qua")
    parser.add_argument(
        "--dpi",
        type=int,
        default=0,
        help="Xuat file in an voi DPI (vi du 300); 0 de tat",
    )
    parser.add_argument(
        "--icc-profile",
        default=None,
        help='Profile mau de nhung: "srgb", duong dan .icc/.icm, hoac bo trong',
    )
    parser.add_argument(
        "--save-stages",
        default=None,
        help="Thu muc luu anh trung gian (input, preprocessed, ...)",
    )
    parser.add_argument(
        "--write-metadata",
        action="store_true",
        help="Ghi sidecar JSON chua tham so va trang thai kiem duyet",
    )
    parser.add_argument(
        "--metadata-status",
        choices=["draft", "reviewed", "approved"],
        default="draft",
        help="Trang thai kiem duyet ghi vao metadata",
    )
    add_processing_args(parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = config_from_args(args)

    try:
        result = restore_image(
            args.input,
            args.output,
            config,
            dpi=args.dpi,
            write_metadata=args.write_metadata,
            metadata_status=args.metadata_status,
            icc_profile=args.icc_profile,
            stages_dir=args.save_stages,
        )
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    height, width = result.shape[:2]
    print(f"Da luu: {args.output}")
    print(f"Kich thuoc: {width}x{height}")
    if args.dpi > 0:
        print(f"DPI: {args.dpi} (kich thuoc in: {width / args.dpi:.1f} x {height / args.dpi:.1f} inch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
