"""Stable dataset/config fingerprints for checkpoint integrity checks."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from research.training.config import DataConfig, TrainingConfig

FINGERPRINT_VERSION = 1

_VOLATILE_FIELDS = frozenset({"created_at"})
_PATH_FIELDS = frozenset(
    {
        "root",
        "checkpoint_dir",
        "metadata_filename",
        "generated_dirname",
        "source_filename",
        "clean_filename",
        "degraded_filename",
        "mask_filename",
        "relative_path",
        "source_path",
    }
)
_PREPROCESSING_FIELDS = (
    "profile",
    "operations",
    "seed",
    "width",
    "height",
    "mode",
    "engine_version",
    "pillow_version",
)
_REQUIRED_FIELDS = (
    "dataset_manifest_hash",
    "dataset_version",
    "split_hash",
    "preprocessing_config_hash",
    "data_config_hash",
)


def _strip_root(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    if len(text) > 1 and text[1] == ":":
        text = text[2:]
    return text.lstrip("/")


def normalize_path(value: Any, root: Any = None) -> str:
    text = str(value or "").replace("\\", "/").strip()
    if not text:
        return ""
    if len(text) > 1 and text[1] == ":":
        text = text[2:]
    while "//" in text:
        text = text.replace("//", "/")
    absolute = text.startswith("/")
    text = text.lstrip("/")
    parts = [part for part in text.split("/") if part and part != "."]
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "generated":
            return "/".join(parts[index + 1 :]) or "."
    root_text = _strip_root(root) if root is not None else ""
    if absolute and root_text and (text == root_text or text.startswith(root_text + "/")):
        return text[len(root_text) :].lstrip("/") or "."
    while text.startswith("./"):
        text = text[2:]
    return text


def _canonical(value: Any, *, root: Any = None, key: Optional[str] = None) -> Any:
    if isinstance(value, dict):
        return {
            str(name): _canonical(item, root=root, key=str(name))
            for name, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(name) not in _VOLATILE_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item, root=root) for item in value]
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist(), root=root, key=key)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return normalize_path(str(value), root=root)
    if isinstance(value, str) and key in _PATH_FIELDS:
        return normalize_path(value, root=root)
    return value


def canonical_json(value: Any, *, root: Any = None) -> str:
    return json.dumps(
        _canonical(value, root=root),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def hash_value(value: Any, *, root: Any = None) -> str:
    return hashlib.sha256(canonical_json(value, root=root).encode("utf-8")).hexdigest()


def _data_config_hash(config: DataConfig) -> str:
    return hash_value(
        {
            "split": config.split,
            "limit": config.limit,
            "require_provenance": bool(config.require_provenance),
            "metadata_filename": normalize_path(config.metadata_filename),
            "generated_dirname": normalize_path(config.generated_dirname),
            "lq_field": config.lq_field,
            "gt_field": config.gt_field,
            "mask_field": config.mask_field,
        }
    )


def pair_dataset_fingerprint(all_rows, selected_rows, config: DataConfig) -> Dict[str, Any]:
    rows = [dict(row) for row in all_rows]
    selected = [dict(row) for row in selected_rows]
    normalization_root = Path(config.root) / config.generated_dirname
    return {
        "dataset_kind": "Phase2PairDataset",
        "dataset_manifest_hash": hash_value(rows, root=normalization_root),
        "dataset_version": hash_value(selected, root=normalization_root),
        "split_hash": hash_value(
            {
                "split": config.split,
                "limit": config.limit,
                "sample_ids": [str(row.get("sample_id", "")) for row in selected],
            }
        ),
        "preprocessing_config_hash": hash_value(
            [{field: row.get(field) for field in _PREPROCESSING_FIELDS} for row in selected]
        ),
        "data_config_hash": _data_config_hash(config),
        "sample_count": len(selected),
        "split": config.split,
        "metadata_filename": normalize_path(config.metadata_filename),
    }


def _array_digest(value: Any) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype.str).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def generic_dataset_fingerprint(dataset, config: DataConfig) -> Dict[str, Any]:
    rows = []
    for index in range(len(dataset)):
        item = dataset[index]
        if not isinstance(item, dict):
            raise ValueError("dataset item phai la dict")
        rows.append(
            {
                "sample_id": str(item.get("sample_id", index)),
                "source_id": str(item.get("source_id", "")),
                "lq": _array_digest(item.get("lq")),
                "gt": _array_digest(item.get("gt")),
                "mask": _array_digest(item.get("mask")),
            }
        )
    return {
        "dataset_kind": type(dataset).__name__,
        "dataset_manifest_hash": hash_value(rows),
        "dataset_version": hash_value(rows),
        "split_hash": hash_value(
            {
                "split": config.split,
                "limit": config.limit,
                "sample_ids": [row["sample_id"] for row in rows],
            }
        ),
        "preprocessing_config_hash": hash_value(
            {"dataset_kind": type(dataset).__name__, "sample_count": len(rows)}
        ),
        "data_config_hash": _data_config_hash(config),
        "sample_count": len(rows),
        "split": config.split,
        "metadata_filename": normalize_path(config.metadata_filename),
    }


def dataset_fingerprint(dataset, config: DataConfig) -> Dict[str, Any]:
    provider = getattr(dataset, "fingerprint", None)
    if callable(provider):
        result = dict(provider())
        if all(field in result for field in _REQUIRED_FIELDS):
            result.setdefault("dataset_kind", type(dataset).__name__)
            result.setdefault("sample_count", len(dataset))
            result.setdefault("split", config.split)
            result.setdefault("metadata_filename", normalize_path(config.metadata_filename))
            return result
    return generic_dataset_fingerprint(dataset, config)


def sampler_config_hash(config: TrainingConfig, sampler: Any = None) -> str:
    return hash_value(
        {
            "sampler_type": type(sampler).__name__ if sampler is not None else "PatchSampler",
            "patch_size": int(config.patch_size),
            "batch_size": int(config.batch_size),
            "fixed_patch": bool(config.fixed_patch),
            "seed": int(config.seed),
        }
    )


def build_training_fingerprint(
    dataset, config: TrainingConfig, *, sampler: Any = None
) -> Dict[str, Any]:
    payload = dataset_fingerprint(dataset, config.data)
    payload["sampler_config_hash"] = sampler_config_hash(config, sampler=sampler)
    return {"format_version": FINGERPRINT_VERSION, **payload}
