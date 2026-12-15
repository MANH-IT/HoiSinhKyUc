"""Do toc do cac buoc nang trong pipeline khong AI (trung vi N lan).

Do tren data/samples/chan_dung_goc.png:
  - gaussian_blur_float 7x7 (sigma 1) tren anh xam va anh 3 kenh
  - IBP x2, 10 vong (anh xam; anh mau = 3 kenh rieng nhu pipeline)
  - tong thoi gian pipeline qua CLI scripts/run_manual.py (anh mau + net mau)

    python scripts/bench_speed.py [--repeat 5] [--output ket_qua.json]
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import dip
from src.filters_manual import to_gray
from src.io_utils import load_image
from src.superres_manual import ibp_upscale

SAMPLE = PROJECT_ROOT / "data" / "samples" / "chan_dung_goc.png"
STROKES = PROJECT_ROOT / "config" / "strokes_example.json"


def median_ms(func, repeat):
    func()  # khoi dong
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        func()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def pipeline_total_ms(repeat, output):
    totals = []
    for _ in range(repeat):
        stdout = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "run_manual.py"), "--input", str(SAMPLE),
             "--output", str(output), "--strokes", str(STROKES)],
            capture_output=True, text=True, check=True,
        ).stdout
        totals.append(float(re.search(r"Tong\s+([\d.]+)", stdout).group(1)))
    return statistics.median(totals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", default=None, help="Ghi ket qua JSON (tuy chon)")
    args = parser.parse_args(argv)

    image = load_image(SAMPLE)
    gray = to_gray(image)
    results = {
        "gauss7_gray_ms": median_ms(lambda: dip.gaussian_blur_float(gray.astype(float), 7, 1.0), args.repeat),
        "gauss7_bgr_ms": median_ms(lambda: dip.gaussian_blur_float(image.astype(float), 7, 1.0), args.repeat),
        "ibp_x2_gray_ms": median_ms(lambda: ibp_upscale(gray, 2, 10), args.repeat),
        "ibp_x2_bgr_ms": median_ms(lambda: [ibp_upscale(image[:, :, c], 2, 10) for c in range(3)], args.repeat),
    }
    tmp = PROJECT_ROOT / "data" / "output" / "_bench_speed.png"
    results["pipeline_total_ms"] = pipeline_total_ms(args.repeat, tmp)
    tmp.unlink(missing_ok=True)

    width = max(map(len, results))
    for name, value in results.items():
        print(f"{name:<{width}}  {value:>10.1f}")
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
