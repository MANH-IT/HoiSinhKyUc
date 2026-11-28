from collections import Counter
from pathlib import Path

import numpy as np

from research.datasets.manifest import read_json, read_jsonl, write_json


def _stats(values):
    values = np.asarray([float(value) for value in values], dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "min": round(float(values.min()), 6),
        "max": round(float(values.max()), 6),
        "mean": round(float(values.mean()), 6),
        "median": round(float(np.median(values)), 6),
    }


def _histogram(values, bins=8):
    values = np.asarray([float(value) for value in values], dtype=np.float64)
    if values.size == 0:
        return []
    counts, edges = np.histogram(values, bins=bins)
    return [
        {
            "from": round(float(edges[index]), 6),
            "to": round(float(edges[index + 1]), 6),
            "count": int(counts[index]),
        }
        for index in range(len(counts))
    ]


def analyze_dataset(output_root):
    root = Path(output_root)
    rows = read_jsonl(root / "metadata" / "samples.jsonl")
    source_manifest = read_json(root / "manifests" / "source_manifest.json")

    sizes = Counter((int(row["width"]), int(row["height"])) for row in rows)
    profiles = Counter(row["profile"] for row in rows)
    splits = Counter(row.get("split", "unknown") for row in rows)
    operations = Counter()
    noise = []
    blur = []
    scratch_counts = []
    missing_counts = []
    missing_area = []
    jpeg_quality = []
    resolution_scale = []
    brightness = []
    contrast = []
    fading_gamma = []
    scratch_intensity = []

    for row in rows:
        for op in row.get("operations", []):
            name = op["name"]
            operations[name] += 1
            params = op.get("params", {})
            if name == "noise":
                noise.append(params["sigma"])
            elif name == "blur":
                blur.append(params["sigma"])
            elif name == "scratches":
                scratch_counts.append(params["count"])
                for detail in op.get("details", []):
                    scratch_intensity.append(detail.get("intensity", 0.0))
            elif name == "missing":
                missing_counts.append(params["count"])
                for detail in op.get("details", []):
                    missing_area.append(detail.get("area_fraction", 0.0))
            elif name == "jpeg":
                jpeg_quality.append(params["quality"])
            elif name == "resolution":
                resolution_scale.append(params["scale"])
            elif name == "fading":
                brightness.append(params["brightness"])
                contrast.append(params["contrast"])
                fading_gamma.append(params["gamma"])

    report = {
        "scope": "synthetic degradation statistics only; not real historical image statistics",
        "counts": {
            "source_images": int(len(source_manifest.get("sources", []))),
            "generated_pairs": int(len(rows)),
            "splits": dict(splits),
        },
        "size_distribution": [
            {"width": width, "height": height, "count": count}
            for (width, height), count in sorted(sizes.items())
        ],
        "profile_distribution": dict(profiles),
        "operation_distribution": dict(operations),
        "parameter_statistics": {
            "noise_sigma_levels": _stats(noise),
            "blur_sigma": _stats(blur),
            "scratch_count": _stats(scratch_counts),
            "scratch_intensity": _stats(scratch_intensity),
            "missing_count": _stats(missing_counts),
            "missing_area_fraction": _stats(missing_area),
            "jpeg_quality": _stats(jpeg_quality),
            "resolution_scale": _stats(resolution_scale),
            "fading_brightness": _stats(brightness),
            "fading_contrast": _stats(contrast),
            "fading_gamma": _stats(fading_gamma),
        },
        "histograms": {
            "noise_sigma_levels": _histogram(noise),
            "blur_sigma": _histogram(blur),
            "jpeg_quality": _histogram(jpeg_quality),
            "resolution_scale": _histogram(resolution_scale),
        },
    }
    return report


def write_analysis(output_root):
    root = Path(output_root)
    report = analyze_dataset(root)
    write_json(root / "reports" / "analysis.json", report)
    return report
