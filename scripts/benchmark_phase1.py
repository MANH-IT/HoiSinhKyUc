import argparse
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from research.dip.bilateral import bilateral_filter
from research.dip.color import rgb_to_gray, rgb_to_hsv
from research.dip.gamma import gamma_correct
from research.dip.noise import estimate_noise
from research.dip.sharpen import unsharp_mask


def _median_call(function, repeat=3):
    durations = []
    result = None
    for _ in range(repeat):
        started = time.perf_counter()
        result = function()
        durations.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(durations), result


def _peak_mib(function):
    tracemalloc.start()
    function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024.0 * 1024.0)


def _random_gray(rng, size):
    return rng.integers(0, 256, size=size, dtype=np.uint8)


def _random_color(rng, size):
    return rng.integers(0, 256, size=(size[0], size[1], 3), dtype=np.uint8)


def benchmark_color(rng, sizes, repeat):
    rows = []
    for size in sizes:
        image = _random_color(rng, size)

        def ours_gray():
            return rgb_to_gray(image)

        def ref_gray():
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        ours_ms, ours = _median_call(ours_gray, repeat)
        reference_ms, reference = _median_call(ref_gray, repeat)
        delta = np.abs(
            ours.astype(np.int16) - reference.astype(np.int16)
        )

        def ours_hsv():
            return rgb_to_hsv(image)

        def ref_hsv():
            return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        hsv_ms, hsv = _median_call(ours_hsv, repeat)
        hsv_reference_ms, hsv_reference = _median_call(ref_hsv, repeat)
        hue_delta = np.abs(
            np.rint(hsv[:, :, 0] / 2.0) % 180.0
            - hsv_reference[:, :, 0].astype(np.float64)
        )
        hue_delta = np.minimum(hue_delta, 180.0 - hue_delta)

        rows.append(
            {
                "size": list(size),
                "rgb_to_gray_ours_ms": round(ours_ms, 3),
                "rgb_to_gray_opencv_ms": round(reference_ms, 3),
                "rgb_to_gray_max_abs_diff": int(delta.max()),
                "rgb_to_hsv_ours_ms": round(hsv_ms, 3),
                "rgb_to_hsv_opencv_ms": round(hsv_reference_ms, 3),
                "rgb_to_hsv_max_hue_diff": round(float(hue_delta.max()), 3),
            }
        )
    return rows


def benchmark_bilateral(rng, sizes, repeat):
    rows = []
    radius = 2
    sigma_space = 1.5
    sigma_range = 25.0

    for size in sizes:
        image = _random_gray(rng, size)

        def ours():
            return bilateral_filter(
                image,
                radius=radius,
                sigma_space=sigma_space,
                sigma_range=sigma_range,
            )

        def reference():
            return cv2.bilateralFilter(
                image,
                2 * radius + 1,
                sigma_range,
                sigma_space,
            )

        ours_ms, ours_image = _median_call(ours, repeat)
        reference_ms, reference_image = _median_call(reference, repeat)
        delta = np.abs(
            ours_image.astype(np.float64)
            - reference_image.astype(np.float64)
        )
        rows.append(
            {
                "size": list(size),
                "radius": radius,
                "sigma_space": sigma_space,
                "sigma_range": sigma_range,
                "ours_ms": round(ours_ms, 3),
                "opencv_ms": round(reference_ms, 3),
                "mean_abs_diff": round(float(delta.mean()), 4),
                "max_abs_diff": round(float(delta.max()), 4),
                "peak_mib_ours": round(_peak_mib(ours), 3),
            }
        )
    return rows


def benchmark_gamma(rng, sizes, repeat):
    rows = []
    gamma = 1.7
    for size in sizes:
        image = _random_gray(rng, size)

        def ours():
            return gamma_correct(image, gamma=gamma)

        def reference():
            return np.clip(
                np.rint(
                    (image.astype(np.float64) / 255.0) ** gamma * 255.0
                ),
                0,
                255,
            ).astype(np.uint8)

        ours_ms, ours_image = _median_call(ours, repeat)
        reference_ms, reference_image = _median_call(reference, repeat)
        delta = np.abs(
            ours_image.astype(np.int16) - reference_image.astype(np.int16)
        )
        rows.append(
            {
                "size": list(size),
                "gamma": gamma,
                "ours_ms": round(ours_ms, 3),
                "numpy_reference_ms": round(reference_ms, 3),
                "max_abs_diff": int(delta.max()),
            }
        )
    return rows


def benchmark_unsharp(rng, sizes, repeat):
    rows = []
    strength = 0.8
    sigma = 1.5
    for size in sizes:
        image = _random_gray(rng, size)

        def ours():
            return unsharp_mask(image, strength=strength, sigma=sigma)

        def reference():
            blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
            values = (
                image.astype(np.float64)
                + strength
                * (image.astype(np.float64) - blurred.astype(np.float64))
            )
            return np.clip(np.rint(values), 0, 255).astype(np.uint8)

        ours_ms, ours_image = _median_call(ours, repeat)
        reference_ms, reference_image = _median_call(reference, repeat)
        delta = np.abs(
            ours_image.astype(np.float64)
            - reference_image.astype(np.float64)
        )
        rows.append(
            {
                "size": list(size),
                "strength": strength,
                "sigma": sigma,
                "ours_ms": round(ours_ms, 3),
                "opencv_reference_ms": round(reference_ms, 3),
                "mean_abs_diff": round(float(delta.mean()), 4),
                "max_abs_diff": round(float(delta.max()), 4),
                "peak_mib_ours": round(_peak_mib(ours), 3),
            }
        )
    return rows


def benchmark_noise(rng, size, repeat):
    rows = []
    for sigma_true in (3.0, 8.0, 15.0, 25.0):
        clean = np.full(size, 140.0)
        noisy = clean + rng.normal(0.0, sigma_true, size=size)
        image = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

        def estimate():
            return estimate_noise(image)

        estimate_ms, estimate = _median_call(estimate, repeat)
        rows.append(
            {
                "size": list(size),
                "sigma_true_levels": sigma_true,
                "estimate_levels": round(float(estimate), 4),
                "relative_error": round(
                    abs(float(estimate) - sigma_true) / sigma_true, 4
                ),
                "estimate_ms": round(estimate_ms, 3),
            }
        )

    step = np.full(size, 100, dtype=np.uint8)
    step[:, size[1] // 2 :] = 190
    rows.append(
        {
            "size": list(size),
            "case": "step_edge_no_noise",
            "estimate_levels": round(float(estimate_noise(step)), 4),
            "note": "sparse sharp edges do not dominate MAD; this case can be underestimated",
        }
    )

    textured = rng.integers(0, 256, size=size, dtype=np.uint8)
    rows.append(
        {
            "size": list(size),
            "case": "textured_no_noise",
            "estimate_levels": round(float(estimate_noise(textured)), 4),
            "note": "dense texture leaks into the residual; estimate is biased upward",
        }
    )
    return rows


def build_report(repeat):
    rng = np.random.default_rng(20261125)
    standard_sizes = [(256, 256), (512, 512), (1024, 1024)]
    bilateral_sizes = [(64, 64), (128, 128), (256, 256)]
    return {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "repeat": repeat,
            "seed": 20261125,
        },
        "conventions": {
            "color": "RGB input; uint8 levels 0-255; float normalized 0-1; HSV H in degrees [0,360), S/V in [0,1]",
            "bilateral": "grayscale; range sigma in 8-bit levels; reflect border; exact sliding-window summation with row chunking",
            "gamma": "forward gamma: normalized output equals normalized input raised to gamma",
            "unsharp": "output = input + strength * (input - Gaussian(input)); threshold in 8-bit levels",
            "noise": "MAD of Gaussian high-pass residual with variance correction; uint8 returns levels, float returns normalized units",
        },
        "results": {
            "color": benchmark_color(rng, standard_sizes, repeat),
            "bilateral": benchmark_bilateral(rng, bilateral_sizes, repeat),
            "gamma": benchmark_gamma(rng, standard_sizes, repeat),
            "unsharp": benchmark_unsharp(rng, standard_sizes, repeat),
            "noise": benchmark_noise(rng, (256, 256), repeat),
        },
        "notes": [
            "OpenCV timings include native optimized code; NumPy timings include Python-level loop overhead in Gaussian and unsharp.",
            "Bilateral benchmark uses smaller images because the exact NumPy implementation is O(H*W*radius^2).",
            "This is Phase 1 evidence only; it does not replace or validate the old project benchmark.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Chay benchmark that nghiem thu Phase 1 Classical DIP."
    )
    parser.add_argument(
        "--output",
        default="docs/research/phase1_benchmark.json",
        help="Duong dan file JSON ket qua.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="So lan chay de lay median.",
    )
    args = parser.parse_args()

    report = build_report(args.repeat)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Da luu benchmark: {output}")
    for name, rows in report["results"].items():
        print(f"{name}: {len(rows)} cases")


if __name__ == "__main__":
    main()
