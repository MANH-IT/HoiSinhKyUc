"""Configuration objects for the Phase 4 CPU training engine."""

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional


def _finite_float(value: Any, name: str) -> float:
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{name} phai huu han")
    return result


def _positive_int(value: Any, name: str) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} phai lon hon 0")
    return result


def _known_keys(cls, data: Dict[str, Any]) -> None:
    allowed = {item.name for item in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"trường cấu hình không hợp lệ: {unknown}")


@dataclass(frozen=True)
class LossConfig:
    """Weights for L1/MSE reconstruction and masked/unmasked regions.

    Mask convention follows Phase 2: 0 is intact, 1 is damaged after
    normalisation from the original 0/255 mask.
    """

    l1_weight: float = 1.0
    mse_weight: float = 0.0
    masked_weight: float = 1.0
    unmasked_weight: float = 0.0
    damage_threshold: float = 0.5

    def __post_init__(self) -> None:
        l1 = _finite_float(self.l1_weight, "l1_weight")
        mse = _finite_float(self.mse_weight, "mse_weight")
        masked = _finite_float(self.masked_weight, "masked_weight")
        unmasked = _finite_float(self.unmasked_weight, "unmasked_weight")
        threshold = _finite_float(self.damage_threshold, "damage_threshold")
        if l1 < 0.0 or mse < 0.0 or l1 + mse <= 0.0:
            raise ValueError("tổng l1_weight va mse_weight phai lon hon 0")
        if masked < 0.0 or unmasked < 0.0 or masked + unmasked <= 0.0:
            raise ValueError("tổng masked_weight va unmasked_weight phai lon hon 0")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("damage_threshold phai nam trong (0, 1]")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LossConfig":
        payload = dict(data or {})
        _known_keys(cls, payload)
        return cls(**payload)


@dataclass(frozen=True)
class OptimizerConfig:
    """Optimizer choice and hyperparameters."""

    name: str = "adam"
    learning_rate: float = 1e-3
    momentum: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        if str(self.name).lower() not in ("sgd", "adam"):
            raise ValueError("optimizer phai la sgd hoac adam")
        lr = _finite_float(self.learning_rate, "learning_rate")
        momentum = _finite_float(self.momentum, "momentum")
        beta1 = _finite_float(self.beta1, "beta1")
        beta2 = _finite_float(self.beta2, "beta2")
        epsilon = _finite_float(self.epsilon, "epsilon")
        decay = _finite_float(self.weight_decay, "weight_decay")
        if lr <= 0.0:
            raise ValueError("learning_rate phai lon hon 0")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum phai nam trong [0, 1)")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("beta1 va beta2 phai nam trong [0, 1)")
        if epsilon <= 0.0:
            raise ValueError("epsilon phai lon hon 0")
        if decay < 0.0:
            raise ValueError("weight_decay khong duoc am")

    @property
    def normalized_name(self) -> str:
        return str(self.name).lower()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptimizerConfig":
        payload = dict(data or {})
        _known_keys(cls, payload)
        return cls(**payload)


@dataclass(frozen=True)
class DataConfig:
    """Manifest reader settings for the Phase 2 dataset layout."""

    root: str = "research_data"
    split: str = "train"
    metadata_filename: str = "metadata/samples.jsonl"
    generated_dirname: str = "generated"
    lq_field: str = "degraded_filename"
    gt_field: str = "clean_filename"
    mask_field: str = "mask_filename"
    limit: Optional[int] = None
    require_provenance: bool = True

    def __post_init__(self) -> None:
        if not str(self.root).strip():
            raise ValueError("root khong duoc rong")
        if not str(self.split).strip():
            raise ValueError("split khong duoc rong")
        if self.limit is not None:
            _positive_int(self.limit, "limit")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DataConfig":
        payload = dict(data or {})
        _known_keys(cls, payload)
        return cls(**payload)


@dataclass(frozen=True)
class TrainingConfig:
    """Explicit, serialisable configuration for one training run."""

    run_id: str = "phase4-run"
    seed: int = 20261125
    epochs: int = 1
    batch_size: int = 1
    patch_size: int = 32
    max_steps: Optional[int] = None
    checkpoint_interval: int = 10
    logging_interval: int = 1
    gradient_clip: Optional[float] = None
    fixed_patch: bool = False
    checkpoint_dir: str = "research_data/phase4/checkpoints"
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self) -> None:
        if not str(self.run_id).strip():
            raise ValueError("run_id khong duoc rong")
        if int(self.seed) < 0:
            raise ValueError("seed khong duoc am")
        _positive_int(self.epochs, "epochs")
        _positive_int(self.batch_size, "batch_size")
        _positive_int(self.patch_size, "patch_size")
        _positive_int(self.checkpoint_interval, "checkpoint_interval")
        _positive_int(self.logging_interval, "logging_interval")
        if self.max_steps is not None:
            _positive_int(self.max_steps, "max_steps")
        if self.gradient_clip is not None:
            clip = _finite_float(self.gradient_clip, "gradient_clip")
            if clip <= 0.0:
                raise ValueError("gradient_clip phai lon hon 0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "patch_size": self.patch_size,
            "max_steps": self.max_steps,
            "checkpoint_interval": self.checkpoint_interval,
            "logging_interval": self.logging_interval,
            "gradient_clip": self.gradient_clip,
            "fixed_patch": self.fixed_patch,
            "checkpoint_dir": self.checkpoint_dir,
            "optimizer": self.optimizer.to_dict(),
            "loss": self.loss.to_dict(),
            "data": self.data.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        payload = dict(data or {})
        _known_keys(cls, payload)
        optimizer = OptimizerConfig.from_dict(payload.pop("optimizer", {}))
        loss = LossConfig.from_dict(payload.pop("loss", {}))
        dataset = DataConfig.from_dict(payload.pop("data", {}))
        return cls(optimizer=optimizer, loss=loss, data=dataset, **payload)
