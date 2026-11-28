"""Minimal deterministic training loop for the NumPy HKR-Net."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from research.models.hkr_net.core import Tensor
from research.training.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from research.training.config import TrainingConfig
from research.training.fingerprint import build_training_fingerprint
from research.training.losses import mask_aware_reconstruction_loss
from research.training.optimizers import (
    build_optimizer,
    clip_grad_norm,
    global_grad_norm,
)
from research.training.patch_sampler import PatchSampler, collate_patches


class MetricsLogger:
    """Append one JSON line per logged step so a resumed run keeps history."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def count(self) -> int:
        if not self.path.is_file():
            return 0
        return sum(1 for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip())


class Trainer:
    """Train a HKR-Net on validated LQ/GT/mask pairs."""

    def __init__(self, model, config: TrainingConfig, dataset, *, optimizer=None, sampler=None) -> None:
        if len(dataset) < 1:
            raise ValueError("dataset rong")
        self.model = model
        self.config = config
        self.dataset = dataset
        self.optimizer = optimizer if optimizer is not None else build_optimizer(
            model.parameters(), config.optimizer
        )
        self.sampler = sampler if sampler is not None else PatchSampler(config.patch_size)
        self.rng = np.random.default_rng(config.seed)
        self.epoch = 0
        self.global_step = 0
        self.history: list = []
        self.best_loss = float("inf")
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.logger = MetricsLogger(self.checkpoint_dir / f"{config.run_id}-metrics.jsonl")

    def _integrity_payload(self) -> Dict[str, Any]:
        return build_training_fingerprint(self.dataset, self.config, sampler=self.sampler)

    def _batch(self, item: Dict[str, Any]):
        patches = [
            self.sampler.sample(
                item["lq"],
                item["gt"],
                item["mask"],
                self.rng,
                fixed=self.config.fixed_patch,
            )
            for _ in range(self.config.batch_size)
        ]
        lq = Tensor(collate_patches([patch[0] for patch in patches]))
        gt = collate_patches([patch[1] for patch in patches])
        mask = Tensor(collate_patches([patch[2] for patch in patches]))
        return lq, gt, mask

    def train_step(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Run one forward/backward/update and return its metrics."""

        lq, gt, mask = self._batch(item)
        self.model.zero_grad()
        prediction = self.model.forward(lq, mask=mask if self.model.config.mask_aware else None)
        loss = mask_aware_reconstruction_loss(
            prediction,
            gt,
            mask.data,
            l1_weight=self.config.loss.l1_weight,
            mse_weight=self.config.loss.mse_weight,
            masked_weight=self.config.loss.masked_weight,
            unmasked_weight=self.config.loss.unmasked_weight,
            damage_threshold=self.config.loss.damage_threshold,
        )
        loss.backward()
        parameters = self.model.parameters()
        gradient_norm = global_grad_norm(parameters)
        if self.config.gradient_clip is not None:
            gradient_norm = clip_grad_norm(parameters, self.config.gradient_clip)
        self.optimizer.step()
        self.global_step += 1
        record = {
            "epoch": self.epoch,
            "step": self.global_step,
            "sample_id": item.get("sample_id", "unknown"),
            "loss": float(loss.data),
            "grad_norm": gradient_norm,
            "masked_count": int(loss.masked_count),
            "unmasked_count": int(loss.unmasked_count),
            "mask_fallback": dict(loss.mask_fallback),
        }
        self.best_loss = min(self.best_loss, record["loss"])
        return record

    def _record(self, record: Dict[str, Any]) -> None:
        self.history.append(dict(record))
        if self.global_step % self.config.logging_interval == 0:
            self.logger.log(record)

    def save_checkpoint(self, record: Optional[Dict[str, Any]] = None) -> Path:
        """Write a checkpoint for the current step and return its path."""

        if record is None:
            if not self.history:
                raise ValueError("chua co step nao de luu checkpoint")
            record = self.history[-1]
        path = self.checkpoint_dir / f"checkpoint-{self.global_step}.json"
        return save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            config=self.config,
            epoch=self.epoch,
            step=self.global_step,
            history=self.history,
            rng_state=self.rng.bit_generator.state,
            metadata={"run_id": self.config.run_id, "last_loss": record["loss"]},
            integrity=self._integrity_payload(),
        )

    def train(self, *, max_steps: Optional[int] = None) -> Sequence[Dict[str, Any]]:
        """Train until config epochs or an explicit absolute step target."""

        target = self.config.max_steps if max_steps is None else max_steps
        if target is not None:
            target = int(target)
            if target <= 0:
                raise ValueError("max_steps phai lon hon 0")
            if self.global_step >= target:
                return self.history
        while True:
            if target is not None and self.global_step >= target:
                break
            if target is None and self.epoch >= self.config.epochs:
                break
            for index in self.rng.permutation(len(self.dataset)):
                record = self.train_step(self.dataset[int(index)])
                self._record(record)
                if self.global_step % self.config.checkpoint_interval == 0:
                    self.save_checkpoint(record)
                if target is not None and self.global_step >= target:
                    return self.history
            self.epoch += 1
        return self.history

    def load(self, path, *, integrity_policy: str = "strict") -> Dict[str, Any]:
        """Restore parameters, optimiser state, counters and RNG."""

        info = load_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            expected_integrity=self._integrity_payload(),
            integrity_policy=integrity_policy,
        )
        if info["config"] != self.config:
            raise ValueError("config checkpoint khong khop trainer hien tai")
        restore_rng(self.rng, info["rng_state"])
        self.epoch = info["epoch"]
        self.global_step = info["step"]
        self.history = list(info["history"])
        if self.history:
            self.best_loss = min(float(record["loss"]) for record in self.history)
        return info

    def summary(self) -> Dict[str, Any]:
        return {
            "run_id": self.config.run_id,
            "epoch": self.epoch,
            "step": self.global_step,
            "best_loss": self.best_loss,
            "metrics_lines": self.logger.count(),
            "checkpoint_dir": str(self.checkpoint_dir),
        }
