import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.config import (
    ENGINE_VERSION,
    IMAGE_SUFFIXES,
    make_storage,
)
from research.datasets.manifest import write_json


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image(path, *, min_size=16, max_size=4096):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"khong tim thay file: {path}")
    if path.stat().st_size == 0:
        raise ValueError("file rong")
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("dinh dang khong duoc ho tro")

    try:
        with Image.open(path) as probe:
            probe.verify()
    except Exception as error:
        raise ValueError(f"anh bi loi: {error}") from error

    with Image.open(path) as image:
        original_mode = image.mode
        image_format = image.format
        width, height = image.size
        if width < min_size or height < min_size:
            raise ValueError("kich thuoc anh nho hon nguong")
        if width > max_size or height > max_size:
            raise ValueError("kich thuoc anh lon hon nguong")
        mode = "L" if original_mode == "L" else "RGB"
        converted = image.convert(mode)
        array = np.asarray(converted)

    if array.dtype != np.uint8:
        raise TypeError("anh doc ra khong phai uint8")
    if array.ndim not in (2, 3):
        raise ValueError("anh doc ra co so chieu khong hop le")

    return {
        "array": array,
        "mode": mode,
        "original_mode": original_mode,
        "format": image_format,
        "width": int(width),
        "height": int(height),
        "dtype": str(array.dtype),
    }


def scan_sources(
    directory,
    *,
    dataset_source="user-provided",
    license_name="unknown",
    consent="unknown",
    recursive=True,
    min_size=16,
    max_size=4096,
):
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("thu muc nguon khong ton tai")
    paths = (
        sorted(path for path in root.rglob("*") if path.is_file())
        if recursive
        else sorted(path for path in root.glob("*") if path.is_file())
    )
    paths = [
        path for path in paths if path.suffix.lower() in IMAGE_SUFFIXES
    ]
    name_counts = Counter(path.name for path in paths)
    seen_hashes = {}
    used_ids = set()
    entries = []

    for path in paths:
        relative = path.relative_to(root).as_posix()
        entry = {
            "relative_path": relative,
            "source_path": str(path),
            "dataset_source": dataset_source,
            "license": license_name,
            "consent": consent,
            "bytes": path.stat().st_size,
            "issues": [],
            "valid": False,
        }

        try:
            loaded = load_image(
                path,
                min_size=min_size,
                max_size=max_size,
            )
            entry.update(
                {
                    "width": loaded["width"],
                    "height": loaded["height"],
                    "mode": loaded["mode"],
                    "original_mode": loaded["original_mode"],
                    "format": loaded["format"],
                    "dtype": loaded["dtype"],
                }
            )
            digest = sha256_file(path)
            entry["sha256"] = digest
            source_id = Path(relative).with_suffix("").as_posix()
            if source_id in used_ids:
                entry["issues"].append("source_id_collision")
                source_id = f"{source_id}_{digest[:8]}"
            used_ids.add(source_id)
            entry["source_id"] = source_id

            if digest in seen_hashes:
                entry["issues"].append(f"duplicate_of:{seen_hashes[digest]}")
            else:
                seen_hashes[digest] = source_id
            if name_counts[path.name] > 1:
                entry["issues"].append("filename_collision")
            if license_name == "unknown" or consent == "unknown":
                entry["issues"].append("provenance_unknown")
            entry["valid"] = True
        except (ValueError, TypeError, OSError) as error:
            entry["issues"].append(f"invalid:{error}")
            entry["source_id"] = Path(relative).with_suffix("").as_posix()

        entries.append(entry)

    report = {
        "root": str(root),
        "found": len(entries),
        "valid": sum(1 for entry in entries if entry["valid"]),
        "empty_or_corrupt": sum(
            1
            for entry in entries
            if any(issue.startswith("invalid:") for issue in entry["issues"])
        ),
        "duplicates": sum(
            1
            for entry in entries
            if any(issue.startswith("duplicate_of:") for issue in entry["issues"])
        ),
        "filename_collisions": sum(
            1
            for entry in entries
            if "filename_collision" in entry["issues"]
        ),
        "provenance_unknown": sum(
            1
            for entry in entries
            if "provenance_unknown" in entry["issues"]
        ),
        "entries": entries,
    }
    return entries, report


def build_source_manifest(
    directory,
    output_root,
    *,
    dataset_source="user-provided",
    license_name="unknown",
    consent="unknown",
    recursive=True,
    min_size=16,
    max_size=4096,
):
    root = make_storage(output_root)
    entries, report = scan_sources(
        directory,
        dataset_source=dataset_source,
        license_name=license_name,
        consent=consent,
        recursive=recursive,
        min_size=min_size,
        max_size=max_size,
    )
    valid_entries = [entry for entry in entries if entry["valid"]]
    manifest = {
        "engine_version": ENGINE_VERSION,
        "dataset_source": dataset_source,
        "license": license_name,
        "consent": consent,
        "source_root": str(Path(directory).resolve()),
        "source_count": len(valid_entries),
        "sources": valid_entries,
    }
    manifest_path = write_json(root / "manifests" / "source_manifest.json", manifest)
    report_path = write_json(root / "reports" / "ingest_report.json", report)
    return manifest, report, manifest_path, report_path
