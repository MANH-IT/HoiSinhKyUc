import json
from pathlib import Path

from src.export import save_print
from src.io_utils import load_image
from src.pipeline import restore_array
from src.quality import analyze

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

FORMAT_EXTENSIONS = {
    "png": ".png",
    "tif": ".tif",
    "jpg": ".jpg",
}


def collect_images(input_path, recursive=False):
    input_path = Path(input_path)
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTENSIONS:
            return [input_path]
        return []

    if not input_path.is_dir():
        raise FileNotFoundError(f"Khong tim thay thu muc anh: {input_path}")

    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def output_path_for(source, input_root, output_dir, fmt="png"):
    if fmt not in FORMAT_EXTENSIONS:
        raise ValueError(f"Dinh dang khong ho tro: {fmt}")
    extension = FORMAT_EXTENSIONS[fmt]

    source = Path(source)
    input_root = Path(input_root)
    if input_root.is_dir():
        relative = source.relative_to(input_root)
    else:
        relative = Path(source.name)

    return (Path(output_dir) / relative).with_suffix(extension)


def process_batch(
    images,
    output_dir,
    config,
    fmt="png",
    dpi=300,
    icc_profile=None,
    input_root=None,
    skip_existing=False,
    write_metadata=False,
    metadata_status="draft",
    on_progress=None,
):
    results = []
    for index, source in enumerate(images, start=1):
        source = Path(source)
        root = input_root if input_root is not None else source.parent
        target = output_path_for(source, root, output_dir, fmt=fmt)

        if skip_existing and target.exists():
            entry = {
                "input": str(source),
                "output": str(target),
                "status": "skipped",
                "error": None,
            }
            results.append(entry)
            if on_progress:
                on_progress(index, len(images), entry)
            continue

        try:
            image = load_image(source)
            before = analyze(image)
            restored = restore_array(image, config)
            save_print(target, restored, dpi=dpi, icc_profile=icc_profile)
            entry = {
                "input": str(source),
                "output": str(target),
                "status": "ok",
                "error": None,
                "before": before,
                "after": analyze(restored),
            }
            if write_metadata:
                from src.metadata import build_record, write_sidecar

                record = build_record(
                    source,
                    target,
                    config,
                    status=metadata_status,
                    metrics={"before": before, "after": analyze(restored)},
                )
                write_sidecar(target, record)
        except Exception as exc:
            entry = {
                "input": str(source),
                "output": str(target),
                "status": "error",
                "error": str(exc),
            }

        results.append(entry)
        if on_progress:
            on_progress(index, len(images), entry)

    return results


def build_report(results):
    ok = sum(1 for entry in results if entry["status"] == "ok")
    failed = sum(1 for entry in results if entry["status"] == "error")
    skipped = sum(1 for entry in results if entry["status"] == "skipped")
    return {
        "count": len(results),
        "ok": ok,
        "failed": failed,
        "skipped": skipped,
        "results": results,
    }


def write_report(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(results)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
