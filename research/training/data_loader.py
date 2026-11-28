"""Read Phase 2 LQ/GT/mask metadata without touching source photographs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from research.datasets.manifest import read_jsonl
from research.training.config import DataConfig
from research.training.fingerprint import pair_dataset_fingerprint


class DatasetError(Exception):
    """Raised when a training sample is missing, malformed or unverifiable."""


@dataclass(frozen=True)
class TrainingSample:
    sample_id: str
    source_id: str
    license: str
    consent: str
    split: str
    lq_path: Path
    gt_path: Path
    mask_path: Optional[Path]


def _safe_relative(value: Any, field: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise DatasetError(f"thieu {field}")
    path = Path(text)
    if path.is_absolute() or ".." in path.parts:
        raise DatasetError(f"{field} khong duoc la duong dan tuyet doi hoac chua '..'")
    return path


def _read_rgb(path: Path, label: str) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise DatasetError(f"khong doc duoc {label}: {path}") from error


def _read_mask(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            data = np.asarray(image.convert("L"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise DatasetError(f"khong doc duoc mask: {path}") from error
    if not np.isin(data, (0, 255)).all():
        raise DatasetError(f"mask khong nhi phan (0/255): {path}")
    return data


class PairDataset:
    """A validated, immutable view of selected metadata rows."""

    def __init__(
        self,
        samples: List[TrainingSample],
        *,
        rows=None,
        selected_rows=None,
        config: Optional[DataConfig] = None,
    ) -> None:
        self._samples = tuple(samples)
        self._rows = tuple(rows or ())
        self._selected_rows_data = tuple(selected_rows or ())
        self._config = config

    @classmethod
    def from_config(cls, config: DataConfig) -> "PairDataset":
        root = Path(config.root)
        metadata_path = root / config.metadata_filename
        if not metadata_path.is_file():
            raise DatasetError(f"khong tim thay metadata: {metadata_path}")
        selected: List[TrainingSample] = []
        selected_rows: List[Dict[str, Any]] = []
        all_rows = read_jsonl(metadata_path)
        for row in all_rows:
            if str(row.get("split", "")) != config.split:
                continue
            sample_id = str(row.get("sample_id", "")).strip()
            if not sample_id:
                raise DatasetError("sample_id rong trong metadata")
            license_name = str(row.get("license", "")).strip()
            consent = str(row.get("consent", "")).strip()
            if config.require_provenance and (not license_name or not consent):
                raise DatasetError(f"sample {sample_id} thieu license hoac consent")
            generated = root / config.generated_dirname
            lq_path = generated / _safe_relative(row.get(config.lq_field), config.lq_field)
            gt_path = generated / _safe_relative(row.get(config.gt_field), config.gt_field)
            mask_value = row.get(config.mask_field)
            mask_path = (
                generated / _safe_relative(mask_value, config.mask_field)
                if mask_value
                else None
            )
            for path in (lq_path, gt_path, mask_path):
                if path is not None and not path.is_file():
                    raise DatasetError(f"thieu file: {path}")
            selected.append(
                TrainingSample(
                    sample_id=sample_id,
                    source_id=str(row.get("source_id", "unknown")),
                    license=license_name,
                    consent=consent,
                    split=config.split,
                    lq_path=lq_path,
                    gt_path=gt_path,
                    mask_path=mask_path,
                )
            )
            selected_rows.append(dict(row))
            if config.limit is not None and len(selected) >= config.limit:
                break
        if not selected:
            raise DatasetError(f"khong co sample nao cho split={config.split}")
        return cls(selected, rows=all_rows, selected_rows=selected_rows, config=config)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self._samples[int(index)]
        lq = _read_rgb(sample.lq_path, "lq")
        gt = _read_rgb(sample.gt_path, "gt")
        if lq.shape != gt.shape:
            raise DatasetError(f"LQ va GT khong khop kich thuoc: {sample.sample_id}")
        mask = _read_mask(sample.mask_path) if sample.mask_path is not None else np.zeros(lq.shape[:2], np.uint8)
        if mask.shape != lq.shape[:2]:
            raise DatasetError(f"mask khong khop kich thuoc: {sample.sample_id}")
        return {
            "sample_id": sample.sample_id,
            "source_id": sample.source_id,
            "license": sample.license,
            "consent": sample.consent,
            "split": sample.split,
            "lq": lq,
            "gt": gt,
            "mask": mask.astype(np.float32) / 255.0,
        }

    def fingerprint(self) -> Dict[str, Any]:
        if self._config is None:
            return {"dataset_kind": "PairDataset", "sample_count": len(self._samples)}
        return pair_dataset_fingerprint(self._rows, self._selected_rows_data, self._config)

    def summary(self) -> Dict[str, Any]:
        licenses = sorted({sample.license for sample in self._samples})
        consents = sorted({sample.consent for sample in self._samples})
        return {
            "count": len(self._samples),
            "split": sorted({sample.split for sample in self._samples}),
            "licenses": licenses,
            "consents": consents,
            "sample_ids": [sample.sample_id for sample in self._samples],
        }
