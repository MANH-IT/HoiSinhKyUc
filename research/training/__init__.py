"""Phase 4 training engine: losses, optimisers, data, trainer and checkpoints."""

from research.training.checkpoint import (
    CheckpointError,
    CheckpointIntegrityError,
    load_checkpoint,
    save_checkpoint,
)
from research.training.config import DataConfig, LossConfig, OptimizerConfig, TrainingConfig
from research.training.data_loader import DatasetError, PairDataset
from research.training.experiment import run_tiny_overfit
from research.training.fingerprint import build_training_fingerprint
from research.training.patch_sampler import PatchSampler
from research.training.trainer import MetricsLogger, Trainer

__all__ = [
    "CheckpointError",
    "CheckpointIntegrityError",
    "DataConfig",
    "DatasetError",
    "LossConfig",
    "MetricsLogger",
    "OptimizerConfig",
    "PairDataset",
    "PatchSampler",
    "Trainer",
    "TrainingConfig",
    "build_training_fingerprint",
    "load_checkpoint",
    "run_tiny_overfit",
    "save_checkpoint",
]
