"""Synthetic tiny-overfit experiment used as Phase 4 acceptance evidence."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research.datasets.manifest import write_json, utc_now
from research.models.hkr_net.architecture import HKRNet
from research.models.hkr_net.config import HKRNetConfig
from research.models.hkr_net.core import count_parameters
from research.training.config import LossConfig, OptimizerConfig, TrainingConfig
from research.training.trainer import Trainer


@dataclass(frozen=True)
class SyntheticOverfitDataset:
    """One deterministic RGB pair with a rectangular damaged region."""

    size: int = 32
    seed: int = 20261125

    def __post_init__(self) -> None:
        if int(self.size) < 8:
            raise ValueError("size phai toi thieu 8")
        rows, columns = np.indices((int(self.size), int(self.size)), dtype=np.float32)
        clean = np.stack(
            (
                rows * (255.0 / max(1, self.size - 1)),
                columns * (255.0 / max(1, self.size - 1)),
                ((rows + columns) / 2.0),
            ),
            axis=-1,
        ).astype(np.uint8)
        rng = np.random.default_rng(self.seed)
        degraded = np.clip(
            clean.astype(np.float32) + rng.normal(0.0, 12.0, clean.shape), 0.0, 255.0
        ).astype(np.uint8)
        mask = np.zeros(clean.shape[:2], dtype=np.uint8)
        margin = max(2, self.size // 8)
        degraded[margin:-margin, margin:-margin] = 255
        mask[margin:-margin, margin:-margin] = 255
        object.__setattr__(self, "_item", {
            "sample_id": "synthetic-tiny-overfit",
            "source_id": "synthetic",
            "license": "synthetic",
            "consent": "not-applicable",
            "split": "train",
            "lq": degraded,
            "gt": clean,
            "mask": mask.astype(np.float32) / 255.0,
        })

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if int(index) != 0:
            raise IndexError(index)
        return dict(self._item)


def tiny_overfit_model_config(seed: int = 20261125) -> HKRNetConfig:
    return HKRNetConfig(
        base_channels=4,
        levels=1,
        encoder_blocks=(0,),
        decoder_blocks=(0,),
        bottleneck_blocks=0,
        use_attention=False,
        mask_aware=True,
        kernel_size=3,
        seed=seed,
    )


def tiny_overfit_training_config(
    checkpoint_dir: Path,
    *,
    run_id: str,
    steps: int,
    seed: int = 20261125,
) -> TrainingConfig:
    return TrainingConfig(
        run_id=run_id,
        seed=seed,
        epochs=1,
        batch_size=1,
        patch_size=32,
        max_steps=steps,
        checkpoint_interval=max(1, steps // 4),
        logging_interval=1,
        gradient_clip=1.0,
        fixed_patch=True,
        checkpoint_dir=str(checkpoint_dir),
        optimizer=OptimizerConfig(name="adam", learning_rate=0.02),
        loss=LossConfig(
            l1_weight=1.0,
            mse_weight=0.0,
            masked_weight=1.0,
            unmasked_weight=0.25,
            damage_threshold=0.5,
        ),
    )


def run_tiny_overfit(
    output_root,
    *,
    report_path=None,
    steps: int = 40,
    seed: int = 20261125,
) -> Dict[str, Any]:
    """Train, checkpoint, restore, and write a JSON evidence file."""

    root = Path(output_root)
    run_id = f"tiny-overfit-synthetic-{seed}"
    checkpoint_dir = root / "checkpoints" / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dataset = SyntheticOverfitDataset(seed=seed)
    model_config = tiny_overfit_model_config(seed=seed)
    config = tiny_overfit_training_config(checkpoint_dir, run_id=run_id, steps=steps, seed=seed)
    model = HKRNet(model_config)
    initial_parameters = [parameter.data.copy() for parameter in model.parameters()]
    trainer = Trainer(model, config, dataset)
    history = trainer.train()
    final_checkpoint = trainer.save_checkpoint()

    changed = any(
        not np.array_equal(before, after.data)
        for before, after in zip(initial_parameters, model.parameters())
    )
    replica = Trainer(HKRNet(model_config), config, dataset)
    replica.load(final_checkpoint)
    restored_exactly = all(
        np.array_equal(left.data, right.data)
        for left, right in zip(model.parameters(), replica.model.parameters())
    )
    original_metrics = trainer.train_step(dataset[0])
    resumed_metrics = replica.train_step(dataset[0])
    resumed_step_matches = original_metrics["loss"] == resumed_metrics["loss"]

    checkpoints: List[str] = sorted(path.name for path in checkpoint_dir.glob("checkpoint-*.json"))
    report = {
        "experiment": "phase4_tiny_overfit",
        "created_at": utc_now(),
        "data": {
            "source": "synthetic",
            "personal_data": False,
            "sample_id": dataset[0]["sample_id"],
            "size": dataset.size,
            "seed": seed,
            "mask_convention": "0=intact, 255=damaged",
        },
        "model": {
            "parameters": count_parameters(model),
            "config": model_config.to_dict(),
        },
        "training": {
            "run_id": run_id,
            "steps": len(history),
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "best_loss": trainer.best_loss,
            "loss_decreased": history[-1]["loss"] < history[0]["loss"],
            "parameters_changed": changed,
            "gradient_finite": all(np.isfinite(record["grad_norm"]) for record in history),
            "fixed_patch": config.fixed_patch,
            "checkpoints": checkpoints,
            "metrics_file": str(trainer.logger.path),
        },
        "resume": {
            "checkpoint": str(final_checkpoint),
            "restored_exactly": restored_exactly,
            "next_step_loss_match": resumed_step_matches,
        },
    }
    if report_path is not None:
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, report)
    return report


if __name__ == "__main__":
    raise SystemExit("Dung scripts/phase4_tiny_overfit.py de chay thi nghiem.")
