from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.config import (
    OPERATION_ORDER,
    PROFILES,
    REQUIRED_SAMPLE_FIELDS,
    REQUIRED_SOURCE_FIELDS,
    derive_seed,
)
from research.datasets.manifest import read_json, read_jsonl
from research.datasets.split import split_index


def _report():
    return {"ok": True, "errors": [], "warnings": [], "checks": {}}


def _error(report, message):
    report["errors"].append(message)
    report["ok"] = False


def _warn(report, message):
    report["warnings"].append(message)


def _load_array(path):
    with Image.open(path) as image:
        mode = image.mode
        array = np.asarray(image.convert("RGB" if mode not in ("L", "RGB") else mode))
    return array, mode


def validate_source_manifest(manifest):
    report = _report()
    sources = manifest.get("sources", [])
    seen_ids = set()
    seen_paths = set()

    for index, source in enumerate(sources):
        for field in REQUIRED_SOURCE_FIELDS:
            if field not in source:
                _error(report, f"source[{index}] thieu {field}")
        source_id = source.get("source_id")
        if source_id in seen_ids:
            _error(report, f"source_id trung: {source_id}")
        seen_ids.add(source_id)
        path = source.get("source_path")
        if path in seen_paths:
            _error(report, f"source_path trung: {path}")
        seen_paths.add(path)
        if path and not Path(path).is_file():
            _error(report, f"khong tim thay anh nguon: {path}")
        if source.get("license") == "unknown" or source.get("consent") == "unknown":
            _warn(report, f"provenance chua ro: {source_id}")

    report["checks"]["source_count"] = len(sources)
    return report


def validate_metadata(rows):
    report = _report()
    seen_ids = set()

    for index, row in enumerate(rows):
        for field in REQUIRED_SAMPLE_FIELDS:
            if field not in row:
                _error(report, f"sample[{index}] thieu {field}")
        sample_id = row.get("sample_id")
        if sample_id in seen_ids:
            _error(report, f"sample_id trung: {sample_id}")
        seen_ids.add(sample_id)

        seed = row.get("seed")
        if not isinstance(seed, int):
            _error(report, f"sample[{sample_id}] seed khong hop le")
        else:
            for op in row.get("operations", []):
                expected = derive_seed(seed, op.get("name"), op.get("seed_index", 0))
                if int(op.get("seed", -1)) != expected:
                    _error(
                        report,
                        f"sample[{sample_id}] seed operation khong khop: {op.get('name')}",
                    )

        profile = PROFILES.get(row.get("profile"))
        if profile is None:
            _error(report, f"sample[{sample_id}] profile khong ton tai")
            continue
        for op in row.get("operations", []):
            name = op.get("name")
            if name not in OPERATION_ORDER:
                _error(report, f"sample[{sample_id}] operation la: {name}")
                continue
            params = op.get("params", {})
            for key, value in params.items():
                range_key = f"{key}_range"
                if range_key in profile[name] and isinstance(value, (int, float)):
                    low, high = profile[name][range_key]
                    if not float(low) <= float(value) <= float(high):
                        _error(
                            report,
                            f"sample[{sample_id}] {name}.{key} ngoai khoang",
                        )

    report["checks"]["sample_count"] = len(rows)
    return report


def validate_pair(row, output_root):
    report = _report()
    root = Path(output_root)
    sample_id = row.get("sample_id", "unknown")
    width = int(row.get("width", 0))
    height = int(row.get("height", 0))
    expected_mode = row.get("mode", "RGB")
    expected_channels = 1 if expected_mode == "L" else 3

    paths = {
        "clean": root / "generated" / row.get("clean_filename", ""),
        "degraded": root / "generated" / row.get("degraded_filename", ""),
    }
    if row.get("mask_filename"):
        paths["mask"] = root / "generated" / row["mask_filename"]

    arrays = {}
    for name, path in paths.items():
        if not path.is_file():
            _error(report, f"sample[{sample_id}] thieu file {name}")
            continue
        try:
            arrays[name], _ = _load_array(path)
        except Exception as error:
            _error(report, f"sample[{sample_id}] doc loi {name}: {error}")

    for name in ("clean", "degraded"):
        array = arrays.get(name)
        if array is None:
            continue
        if array.shape[:2] != (height, width):
            _error(report, f"sample[{sample_id}] {name} sai kich thuoc")
        if array.shape[2] != expected_channels:
            _error(report, f"sample[{sample_id}] {name} sai so kenh")
        if array.dtype != np.uint8:
            _error(report, f"sample[{sample_id}] {name} khong phai uint8")
        if array.min() < 0 or array.max() > 255:
            _error(report, f"sample[{sample_id}] {name} ngoai [0,255]")

    clean = arrays.get("clean")
    degraded = arrays.get("degraded")
    if clean is not None and degraded is not None and clean.shape != degraded.shape:
        _error(report, f"sample[{sample_id}] cap clean/degraded khong khop shape")

    mask = arrays.get("mask")
    if mask is not None:
        if mask.ndim != 2 or mask.shape != (height, width):
            _error(report, f"sample[{sample_id}] mask sai kich thuoc")
        else:
            if mask.dtype != np.uint8:
                _error(report, f"sample[{sample_id}] mask khong phai uint8")
            values = np.unique(mask)
            if values.min() < 0 or values.max() > 255:
                _error(report, f"sample[{sample_id}] mask ngoai [0,255]")
            if not np.isin(values, (0, 255)).all():
                _warn(report, f"sample[{sample_id}] mask co gia tri trung gian")

    return report


def validate_split(splits, rows):
    report = _report()
    try:
        index = split_index(splits)
    except ValueError as error:
        _error(report, str(error))
        return report

    for row in rows:
        source_id = row.get("source_id")
        expected = index.get(source_id)
        if expected is None:
            _error(report, f"sample[{row.get('sample_id')}] source khong co trong split")
        elif row.get("split") != expected:
            _error(report, f"sample[{row.get('sample_id')}] split khong khop")

    report["checks"]["split_counts"] = {
        name: len(ids) for name, ids in splits.items()
    }
    return report


def validate_dataset(output_root):
    root = Path(output_root)
    result = _report()

    manifest_path = root / "manifests" / "source_manifest.json"
    if not manifest_path.is_file():
        _error(result, "thieu source_manifest.json")
        manifest = {}
    else:
        manifest = read_json(manifest_path)

    samples_path = root / "metadata" / "samples.jsonl"
    if not samples_path.is_file():
        _error(result, "thieu samples.jsonl")
        rows = []
    else:
        rows = read_jsonl(samples_path)

    splits_path = root / "splits" / "split_manifest.json"
    if not splits_path.is_file():
        _error(result, "thieu split_manifest.json")
        splits = {"train": [], "val": [], "test": []}
    else:
        splits = {
            name: read_json(root / "splits" / f"{name}.json")
            for name in ("train", "val", "test")
        }

    parts = [validate_source_manifest(manifest), validate_metadata(rows)]
    parts.append(validate_split(splits, rows))
    for row in rows:
        parts.append(validate_pair(row, root))

    for part in parts:
        result["errors"].extend(part["errors"])
        result["warnings"].extend(part["warnings"])
        result["checks"].update(part["checks"])
    result["ok"] = not result["errors"]
    return result
