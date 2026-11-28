import json
from datetime import datetime, timezone
from pathlib import Path

from research.datasets.config import (
    ENGINE_VERSION,
    PILLOW_VERSION,
    REQUIRED_SAMPLE_FIELDS,
)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def read_jsonl(path):
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def make_sample_metadata(
    source,
    *,
    sample_id,
    seed,
    profile,
    operations,
    clean_filename,
    degraded_filename,
    mask_filename=None,
    width=None,
    height=None,
    mode=None,
):
    metadata = {
        "sample_id": sample_id,
        "source_id": source["source_id"],
        "dataset_source": source.get("dataset_source", "unknown"),
        "license": source.get("license", "unknown"),
        "consent": source.get("consent", "unknown"),
        "source_filename": source["relative_path"],
        "width": int(width if width is not None else source["width"]),
        "height": int(height if height is not None else source["height"]),
        "mode": mode if mode is not None else source["mode"],
        "seed": int(seed),
        "profile": profile,
        "operations": operations,
        "clean_filename": clean_filename,
        "degraded_filename": degraded_filename,
        "mask_filename": mask_filename,
        "engine_version": ENGINE_VERSION,
        "pillow_version": PILLOW_VERSION,
        "created_at": utc_now(),
    }
    for field in REQUIRED_SAMPLE_FIELDS:
        if field not in metadata:
            raise ValueError(f"metadata thieu truong: {field}")
    return metadata
