import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark import (
    default_methods,
    format_inpaint_markdown,
    format_markdown,
    inpaint_methods,
    run_benchmark,
    run_inpaint_benchmark,
    write_csv,
    write_inpaint_markdown,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark phuc che anh: tao suy giam tong hop tu anh sach, "
            "chay tung phuong phap va do PSNR/SSIM/thoi gian"
        ),
    )
    parser.add_argument(
        "--input",
        default="data/input",
        help="Thu muc hoac mot file anh sach (mac dinh data/input)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Chi dung N anh dau tien (0 = tat ca)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Quet ca thu muc con",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=512,
        help="Thu nho canh dai ve toi da N pixel (0 = giu nguyen)",
    )
    parser.add_argument(
        "--methods",
        default=None,
        help="Danh sach phuong phap, ngan cach dau phay (mac dinh tat ca)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed tao nhieu")
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="So lan chay moi phuong phap de lay trung vi thoi gian",
    )
    parser.add_argument(
        "--blur-sigma",
        type=float,
        default=1.2,
        help="Do mo Gaussian khi tao suy giam (0 = tat)",
    )
    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=12.0,
        help="Do lech chuan nhieu khi tao suy giam (0 = tat)",
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=0.7,
        help="He so tuong phan khi tao suy giam (1 = giu nguyen)",
    )
    parser.add_argument(
        "--brightness",
        type=float,
        default=-10.0,
        help="Do dich sang khi tao suy giam",
    )
    parser.add_argument(
        "--output",
        default="data/output/benchmark",
        help="Thu muc chua metrics.csv va report.md",
    )
    parser.add_argument(
        "--inpaint",
        action="store_true",
        help="Chay benchmark 5 phuong phap inpaint va luu inpaint.md",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.inpaint:
        methods = None
        if args.methods:
            methods = [name.strip() for name in args.methods.split(",") if name.strip()]
            unknown = [name for name in methods if name not in inpaint_methods()]
            if unknown:
                print(
                    f"Loi: phuong phap khong ho tro: {', '.join(unknown)}",
                    file=sys.stderr,
                )
                return 1
        try:
            summary = run_inpaint_benchmark(
                args.input,
                methods=methods,
                seed=args.seed,
                repeat=args.repeat,
                limit=args.limit,
                recursive=args.recursive,
                max_size=args.max_size,
            )
        except Exception as exc:
            print(f"Loi: {exc}", file=sys.stderr)
            return 1

        table = format_inpaint_markdown(summary)
        print(table)
        output_dir = Path(args.output)
        report_path = write_inpaint_markdown(output_dir / "inpaint.md", summary)
        print()
        print(f"Da luu bao cao: {report_path}")
        return 0

    methods = None
    if args.methods:
        methods = [name.strip() for name in args.methods.split(",") if name.strip()]
        unknown = [name for name in methods if name not in default_methods()]
        if unknown:
            print(
                f"Loi: phuong phap khong ho tro: {', '.join(unknown)}",
                file=sys.stderr,
            )
            return 1

    degrade_params = {
        "blur_sigma": args.blur_sigma,
        "noise_sigma": args.noise_sigma,
        "contrast": args.contrast,
        "brightness": args.brightness,
    }

    try:
        summary = run_benchmark(
            args.input,
            methods=methods,
            seed=args.seed,
            repeat=args.repeat,
            limit=args.limit,
            recursive=args.recursive,
            max_size=args.max_size,
            degrade_params=degrade_params,
        )
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    table = format_markdown(summary)
    print(table)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(output_dir / "metrics.csv", summary)
    report_path = output_dir / "report.md"
    report_path.write_text(table + "\n", encoding="utf-8")

    print()
    print(f"Da luu CSV: {csv_path}")
    print(f"Da luu bao cao: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
