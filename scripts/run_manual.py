"""CLI chay pipeline phuc che 7 buoc khong AI (src.pipeline_manual.restore_manual).

Vi du:
    python scripts/run_manual.py --input data/samples/chan_dung_goc.png \
        --output data/output/ket_qua.png --strokes config/strokes_example.json \
        --save-stages data/output/stages
"""

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.colorize_manual import load_strokes
from src.io_utils import load_image, save_image
from src.pipeline_manual import ManualConfig, restore_manual

# Thu tu cac buoc khi in bang va luu anh trung gian.
STAGE_ORDER = [
    "gray", "fft", "denoise", "defect_mask", "inpaint", "enhance",
    "scribbles", "scribble_mask", "colorize", "upscale", "sharpen",
]


def build_parser():
    parser = argparse.ArgumentParser(description="Phuc che 7 buoc khong AI (thuat toan tu cai dat)")
    parser.add_argument("--input", required=True, help="Duong dan anh goc")
    parser.add_argument("--output", required=True, help="Duong dan anh ket qua")
    parser.add_argument("--strokes", default=None, help="File JSON net mau goi y (tuy chon)")
    parser.add_argument("--no-fft", action="store_true", help="Tat buoc khu luoi in bang FFT notch")
    parser.add_argument("--auto-inpaint", action="store_true",
                        help="Tu phat hien va va vet hong (mask tu dong co the bao nham)")
    parser.add_argument("--upscale", type=int, choices=[1, 2], default=2, help="He so phong to IBP")
    parser.add_argument("--save-stages", default=None, help="Thu muc luu anh tung buoc")
    return parser


def config_from_args(args):
    return ManualConfig(
        fft_notch=not args.no_fft,
        auto_inpaint=args.auto_inpaint,
        upscale=args.upscale,
        strokes=load_strokes(args.strokes) if args.strokes else [],
    )


def stage_to_image(value):
    """Chuyen gia tri trung gian (anh uint8 hoac mask bool) thanh anh ghi duoc."""
    array = np.asarray(value)
    if array.dtype == bool:
        return array.astype(np.uint8) * 255
    return np.clip(array, 0, 255).astype(np.uint8)


def save_stages(stages, directory):
    directory = Path(directory)
    saved = []
    names = [n for n in STAGE_ORDER if n in stages]
    for index, name in enumerate(names, start=1):
        path = save_image(directory / f"{index:02d}_{name}.png", stage_to_image(stages[name]))
        saved.append(path)
    return saved


def format_timing(timing):
    width = max(len(name) for name in timing) if timing else 4
    lines = [f"{'Buoc':<{width}}  {'Thoi gian (ms)':>14}", "-" * (width + 16)]
    for name, ms in timing.items():
        lines.append(f"{name:<{width}}  {ms:>14.1f}")
    lines.append("-" * (width + 16))
    lines.append(f"{'Tong':<{width}}  {sum(timing.values()):>14.1f}")
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    image = load_image(args.input)
    result, stages, timing = restore_manual(image, config_from_args(args))
    output = save_image(args.output, result)

    print(format_timing(timing))
    info = stages.get("info", {})
    print(f"So dinh pho FFT: {info.get('fft_peaks', 0)}")
    if "defect_mask" in stages:
        print(f"Ti le vung hong: {info.get('defect_ratio', 0.0):.2%}")
    print(f"Da luu ket qua: {output}")
    if args.save_stages:
        saved = save_stages(stages, args.save_stages)
        print(f"Da luu {len(saved)} anh trung gian vao: {args.save_stages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
