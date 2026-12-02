import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import PIL
from PIL import Image

from research.datasets import degradation as deg
from research.datasets.config import ENGINE_VERSION, PROFILES
from research.datasets.ingest import build_source_manifest, load_image
from research.datasets.manifest import write_json
from research.datasets.pipeline import (
    compose_degradation,
    generate_dataset,
    generate_pair,
    sample_operations,
)
from research.datasets.split import split_sources, write_splits
from research.datasets.validation import validate_dataset
from research.datasets.analysis import write_analysis


def _median_call(function, repeat):
    durations = []
    result = None
    for _ in range(repeat):
        started = time.perf_counter()
        result = function()
        durations.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(durations), result


def _create_sources(directory, count, size):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    for index in range(count):
        base = np.linspace(0, 255, size[1], dtype=np.float64)
        gradient = np.tile(base, (size[0], 1))
        noise = rng.normal(0.0, 12.0, size=size)
        array = np.clip(np.rint(gradient + noise), 0, 255).astype(np.uint8)
        if index % 2 == 0:
            array = np.stack((array, array[::-1], array[:, ::-1]), axis=2)
        Image.fromarray(array).save(directory / f"synthetic_{index:02d}.png")


def _benchmark_operations(image, repeat):
    operations = {
        "gaussian_noise": lambda: deg.add_gaussian_noise(image, sigma=8.0, seed=1),
        "gaussian_blur": lambda: deg.gaussian_blur_degradation(image, sigma=1.5),
        "scratches": lambda: deg.add_scratches(
            image,
            count=3,
            width_range=(1, 2),
            length_range=(0.04, 0.20),
            intensity_range=(25.0, 60.0),
            seed=2,
        ),
        "missing_mask": lambda: deg.create_missing_mask(
            image,
            count=2,
            area_range=(0.002, 0.015),
            irregularity_range=(0.4, 0.75),
            seed=3,
        ),
        "fading": lambda: deg.apply_fading(
            image,
            brightness=0.9,
            contrast=0.8,
            gamma=1.2,
        ),
        "jpeg": lambda: deg.jpeg_compression(image, quality=55, subsampling=2),
        "resolution": lambda: deg.resolution_degradation(
            image,
            scale=0.6,
            down_filter="BILINEAR",
            up_filter="BICUBIC",
        ),
    }
    rows = []
    for name, function in operations.items():
        duration, result = _median_call(function, repeat)
        rows.append(
            {
                "operation": name,
                "median_ms": round(duration, 4),
                "result_shape": list(np.asarray(result[0] if isinstance(result, tuple) else result).shape),
            }
        )

    sampled = sample_operations(PROFILES["moderate"], seed=99)
    composed_ms, composed = _median_call(
        lambda: compose_degradation(image, sampled),
        repeat,
    )
    rows.append(
        {
            "operation": "composed_moderate",
            "median_ms": round(composed_ms, 4),
            "result_shape": list(composed[0].shape),
            "sampled_operations": [op["name"] for op in sampled],
        }
    )
    return rows


def build_report(repeat):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source_dir = root / "source"
        output_root = root / "out"
        _create_sources(source_dir, count=12, size=(128, 128))

        ingest_ms, (manifest, ingest_report, _, _) = _median_call(
            lambda: build_source_manifest(
                source_dir,
                output_root,
                dataset_source="benchmark-synthetic",
                license_name="synthetic",
                consent="generated",
            ),
            repeat,
        )
        split_ms, (splits, split_metadata) = _median_call(
            lambda: split_sources(manifest["sources"], seed=7),
            repeat,
        )
        write_splits(output_root, splits, split_metadata)

        source = manifest["sources"][0]
        image = load_image(source["source_path"])["array"]
        operation_rows = _benchmark_operations(image, repeat)

        pair_ms, pair = _median_call(
            lambda: generate_pair(
                source,
                output_root,
                profile_name="moderate",
                profile=PROFILES["moderate"],
                seed=123,
                split="train",
            ),
            repeat,
        )
        dataset_ms, rows = _median_call(
            lambda: generate_dataset(
                manifest,
                output_root,
                splits,
                profile_name="moderate",
                seed=7,
                split="train",
                limit=4,
            ),
            repeat,
        )
        validation_ms, validation = _median_call(
            lambda: validate_dataset(output_root),
            repeat,
        )
        analysis_ms, analysis = _median_call(
            lambda: write_analysis(output_root),
            repeat,
        )

        tracemalloc.start()
        generate_pair(
            source,
            output_root,
            profile_name="severe",
            profile=PROFILES["severe"],
            seed=321,
            split="train",
        )
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return {
        "scope": "Phase 2 benchmark on synthetic images generated inside a temporary directory; not real historical data",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "engine_version": ENGINE_VERSION,
            "repeat": repeat,
            "source_count": ingest_report["valid"],
            "image_size": [128, 128],
            "seed": 20261125,
        },
        "results": {
            "ingest_ms": round(ingest_ms, 4),
            "split_ms": round(split_ms, 4),
            "operations": operation_rows,
            "single_pair_ms": round(pair_ms, 4),
            "dataset_4_pairs_ms": round(dataset_ms, 4),
            "validation_ms": round(validation_ms, 4),
            "analysis_ms": round(analysis_ms, 4),
            "generate_pair_peak_mib": round(peak / (1024.0 * 1024.0), 4),
        },
        "checks": {
            "validation_ok": bool(validation["ok"]),
            "validation_errors": validation["errors"][:10],
            "generated_pairs": int(analysis["counts"]["generated_pairs"]),
            "sample_operations": [op["name"] for op in pair["operations"]],
            "split_counts": split_metadata["counts"],
        },
        "notes": [
            "No dataset was downloaded and no source image was modified.",
            "Timings are CPU-only medians over repeated calls in one temporary run.",
            "Synthetic degradation statistics do not describe real archival photographs.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Chay benchmark that nghiem thu Phase 2.")
    parser.add_argument(
        "--output",
        default="docs/research/phase2_benchmark.json",
    )
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    report = build_report(args.repeat)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Da luu benchmark: {output}")
    print(f"Validation: {report['checks']['validation_ok']}")
    print(f"Operations: {len(report['results']['operations'])}")


if __name__ == "__main__":
    main()
