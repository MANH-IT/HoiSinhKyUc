"""Small JSON checkpoint format for the NumPy training engine."""

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from research.datasets.manifest import utc_now
from research.training.config import TrainingConfig

CHECKPOINT_FORMAT = "hkr-phase4-checkpoint"
CHECKPOINT_VERSION = 1
INTEGRITY_FORMAT_VERSION = 1
INTEGRITY_POLICIES = ("strict", "warn", "legacy", "ignore")


class CheckpointError(ValueError):
    """Raised for missing or incompatible checkpoint data."""


class CheckpointIntegrityError(CheckpointError):
    """Raised when checkpoint dataset/config identity cannot be trusted."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


def _validate_integrity_policy(policy: str) -> str:
    if policy not in INTEGRITY_POLICIES:
        raise CheckpointError(
            "integrity_policy khong hop le: "
            + str(policy)
            + " (hop le: "
            + ", ".join(INTEGRITY_POLICIES)
            + ")"
        )
    return policy


def _check_integrity(payload: Dict[str, Any], expected: Optional[Dict[str, Any]], policy: str):
    if expected is None or policy == "ignore":
        return "ignored" if policy == "ignore" and expected is not None else "not_checked"

    actual = payload.get("integrity")
    if not isinstance(actual, dict):
        reason = "missing"
        detail = "checkpoint khong co dataset fingerprint"
    elif actual.get("format_version") != INTEGRITY_FORMAT_VERSION:
        reason = "version"
        detail = "phien ban fingerprint khong tuong thich"
    elif actual != expected:
        reason = "mismatch"
        differing = sorted(
            key
            for key in set(actual) | set(expected)
            if actual.get(key) != expected.get(key)
        )
        detail = "dataset/config khong khop: " + ", ".join(differing)
    else:
        return "ok"

    if policy == "warn" or (policy == "legacy" and reason == "missing"):
        warnings.warn(
            "CHECKPOINT_INTEGRITY_" + reason.upper() + ": " + detail,
            RuntimeWarning,
            stacklevel=4,
        )
        return reason
    raise CheckpointIntegrityError(reason, detail)


def save_checkpoint(
    path,
    *,
    model,
    optimizer,
    config: TrainingConfig,
    epoch: int,
    step: int,
    history: Sequence[Dict[str, Any]],
    rng_state: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    integrity: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write one atomic, JSON-serialisable checkpoint."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    parameters = []
    for index, parameter in enumerate(model.parameters()):
        data = np.asarray(parameter.data, dtype=np.float32)
        if not np.isfinite(data).all():
            raise CheckpointError(f"parameter[{index}] chua NaN hoac Inf")
        parameters.append(
            {
                "index": index,
                "shape": list(data.shape),
                "data": data.tolist(),
            }
        )
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "created_at": utc_now(),
        "config": config.to_dict(),
        "model_config": model.config.to_dict(),
        "epoch": int(epoch),
        "step": int(step),
        "parameters": parameters,
        "optimizer": optimizer.state_dict(),
        "rng_state": rng_state,
        "history": list(history),
        "metadata": dict(metadata or {}),
        "integrity": dict(integrity) if integrity is not None else None,
    }
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=None) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination


def load_checkpoint(
    path,
    *,
    model,
    optimizer=None,
    expected_integrity: Optional[Dict[str, Any]] = None,
    integrity_policy: str = "strict",
):
    """Validate integrity, then restore model/optimizer state."""
    integrity_policy = _validate_integrity_policy(integrity_policy)

    source = Path(path)
    if not source.is_file():
        raise CheckpointError(f"khong tim thay checkpoint: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CheckpointError(f"checkpoint hong: {source}") from error
    if not isinstance(payload, dict):
        raise CheckpointError("checkpoint phai la dict")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError("dinh dang checkpoint khong hop le")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise CheckpointError("phien ban checkpoint khong tuong thich")
    integrity_status = _check_integrity(payload, expected_integrity, integrity_policy)
    if payload.get("model_config") != model.config.to_dict():
        raise CheckpointError("model_config khong khop")
    try:
        config = TrainingConfig.from_dict(payload.get("config", {}))
    except (TypeError, ValueError) as error:
        raise CheckpointError("config checkpoint khong hop le") from error

    parameters = payload.get("parameters")
    model_parameters = model.parameters()
    if not isinstance(parameters, list) or len(parameters) != len(model_parameters):
        raise CheckpointError("so luong parameter khong khop")
    for index, (record, parameter) in enumerate(zip(parameters, model_parameters)):
        if not isinstance(record, dict) or record.get("index") != index:
            raise CheckpointError(f"chi so parameter khong hop le: {index}")
        shape = tuple(record.get("shape", ()))
        if shape != tuple(parameter.shape):
            raise CheckpointError(f"shape parameter khong khop: {index}")
        try:
            values = np.asarray(record.get("data"), dtype=np.float32).reshape(shape)
        except (TypeError, ValueError) as error:
            raise CheckpointError(f"du lieu parameter hong: {index}") from error
        if not np.isfinite(values).all():
            raise CheckpointError(f"parameter chua NaN hoac Inf: {index}")
        parameter.data[...] = values

    if optimizer is not None:
        try:
            optimizer.load_state_dict(payload.get("optimizer", {}))
        except (TypeError, ValueError) as error:
            raise CheckpointError("optimizer state khong hop le") from error

    history = payload.get("history", [])
    if not isinstance(history, list):
        raise CheckpointError("history khong hop le")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise CheckpointError("metadata khong hop le")
    try:
        epoch = int(payload.get("epoch", 0))
        step = int(payload.get("step", 0))
    except (TypeError, ValueError) as error:
        raise CheckpointError("epoch/step khong hop le") from error
    if epoch < 0 or step < 0:
        raise CheckpointError("epoch/step khong duoc am")
    return {
        "epoch": epoch,
        "step": step,
        "history": history,
        "config": config,
        "rng_state": payload.get("rng_state"),
        "metadata": metadata,
        "created_at": payload.get("created_at", ""),
        "integrity": payload.get("integrity"),
        "integrity_status": integrity_status,
    }


def restore_rng(rng, state: Optional[Dict[str, Any]]):
    """Restore a ``np.random.Generator`` from checkpoint state."""

    if state is None:
        return rng
    try:
        rng.bit_generator.state = state
    except (TypeError, ValueError, KeyError) as error:
        raise CheckpointError("rng_state khong hop le") from error
    return rng


def latest_checkpoint(directory, prefix: str = "checkpoint-") -> Optional[Path]:
    """Return the highest-numbered ``checkpoint-<step>.json`` file."""

    root = Path(directory)
    if not root.is_dir():
        return None
    candidates = []
    for path in root.glob(f"{prefix}*.json"):
        suffix = path.name[len(prefix) : -5]
        if suffix.isdigit():
            candidates.append((int(suffix), path))
    return max(candidates)[1] if candidates else None
