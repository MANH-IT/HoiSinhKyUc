import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.io_utils import load_image
from src.metrics import evaluate
from src.quality import analyze, format_report


def build_parser():
    parser = argparse.ArgumentParser(
        description="So sanh chi so chat luong anh truoc / sau phuc che",
    )
    parser.add_argument("--before", required=True, help="Anh goc")
    parser.add_argument("--after", required=True, help="Anh sau phuc che")
    parser.add_argument(
        "--reference",
        default=None,
        help="Anh sach de tinh PSNR/SSIM (tuy chon)",
    )
    return parser


def _fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float) and value == float("inf"):
        return "inf"
    return f"{value:.2f}"


def format_metrics(before, after):
    lines = [
        f"{'Metric':<22}{'Before':>14}{'After':>14}",
        "-" * 50,
        f"{'PSNR (dB)':<22}{_fmt(before['psnr']):>14}"
        f"{_fmt(after['psnr']):>14}",
        f"{'SSIM':<22}{_fmt(before['ssim']):>14}{_fmt(after['ssim']):>14}",
        f"{'Entropy':<22}{_fmt(before['entropy']):>14}"
        f"{_fmt(after['entropy']):>14}",
    ]
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)

    try:
        before_image = load_image(args.before)
        after_image = load_image(args.after)
        reference_image = (
            load_image(args.reference) if args.reference else None
        )
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    before = analyze(before_image)
    after = analyze(after_image)
    print(format_report(before, after))

    if reference_image is not None:
        if reference_image.shape != before_image.shape:
            print(
                "Bo qua PSNR/SSIM: kich thuoc anh tham chieu khong khop.",
                file=sys.stderr,
            )
        else:
            print()
            print("So voi anh tham chieu:")
            print(
                format_metrics(
                    evaluate(reference_image, before_image),
                    evaluate(reference_image, after_image),
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
