import json
import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from research.datasets.manifest import write_jsonl
from research.models.hkr_net.architecture import HKRNet
from research.models.hkr_net.config import HKRNetConfig
from research.training.checkpoint import (
    CheckpointIntegrityError,
    latest_checkpoint,
    load_checkpoint,
    restore_rng,
)
from research.training.config import DataConfig, LossConfig, OptimizerConfig, TrainingConfig
from research.training.data_loader import PairDataset
from research.training.fingerprint import (
    build_training_fingerprint,
    canonical_json,
    hash_value,
    normalize_path,
    pair_dataset_fingerprint,
)
from research.training.trainer import Trainer


def write_pair(root, sample_id, *, split="train", profile="v1", operations=None):
    generated = root / "generated"
    clean_name = f"clean/{sample_id}.png"
    degraded_name = f"degraded/{sample_id}.png"
    mask_name = f"masks/{sample_id}.png"
    arrays = (
        (clean_name, np.full((8, 8, 3), 100, np.uint8)),
        (degraded_name, np.full((8, 8, 3), 50, np.uint8)),
    )
    for relative, array in arrays:
        path = generated / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)
    mask = np.zeros((8, 8), np.uint8)
    mask[2:4, 2:4] = 255
    path = generated / mask_name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(path)
    return {
        "sample_id": sample_id,
        "source_id": f"src-{sample_id}",
        "license": "test-licence",
        "consent": "granted",
        "split": split,
        "width": 8,
        "height": 8,
        "profile": profile,
        "operations": list(operations or ["denoise"]),
        "created_at": "2026-11-27T00:00:00+00:00",
        "clean_filename": clean_name,
        "degraded_filename": degraded_name,
        "mask_filename": mask_name,
    }


class SyntheticDataset:
    def __init__(self, count=2, size=8, seed=4):
        rng = np.random.default_rng(seed)
        self.items = []
        for index in range(count):
            base = int(rng.integers(20, 220))
            gt = np.full((size, size, 3), base, np.uint8)
            lq = np.clip(gt.astype(np.int16) + 15, 0, 255).astype(np.uint8)
            mask = np.zeros((size, size), np.uint8)
            mask[2:5, 2:6] = 255
            self.items.append(
                {
                    "sample_id": f"synthetic-{index}",
                    "source_id": "synthetic",
                    "license": "synthetic",
                    "consent": "granted",
                    "split": "train",
                    "lq": lq,
                    "gt": gt,
                    "mask": mask.astype(np.float32) / 255.0,
                }
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[int(index)]


def model_config():
    return HKRNetConfig(
        base_channels=2,
        levels=1,
        encoder_blocks=(0,),
        decoder_blocks=(0,),
        bottleneck_blocks=0,
        use_attention=False,
        mask_aware=True,
        kernel_size=3,
        seed=7,
    )


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.checkpoint_dir = self.root / "checkpoints"

    def tearDown(self):
        self.temp.cleanup()

    def data_config(self, **kwargs):
        defaults = {"root": str(self.root), "split": "train"}
        defaults.update(kwargs)
        return DataConfig(**defaults)

    def training_config(self, **kwargs):
        defaults = {
            "run_id": "fingerprint-test",
            "seed": 3,
            "epochs": 1,
            "batch_size": 1,
            "patch_size": 8,
            "max_steps": 2,
            "checkpoint_interval": 1,
            "fixed_patch": True,
            "checkpoint_dir": str(self.checkpoint_dir),
            "optimizer": OptimizerConfig(name="adam", learning_rate=0.05),
            "loss": LossConfig(
                l1_weight=1.0,
                mse_weight=0.0,
                masked_weight=1.0,
                unmasked_weight=0.0,
            ),
        }
        defaults.update(kwargs)
        return TrainingConfig(**defaults)

    def write_manifest(self, rows):
        write_jsonl(self.root / "metadata" / "samples.jsonl", rows)

    def test_canonical_json_ignores_key_order_and_volatile_fields(self):
        first = canonical_json({"b": 1, "a": 2, "created_at": "x"})
        second = canonical_json({"a": 2, "b": 1, "created_at": "y"})
        self.assertEqual(first, second)
        self.assertEqual(hash_value({"a": 1}), hash_value({"a": 1, "created_at": "z"}))

    def test_path_normalization_is_stable(self):
        self.assertEqual(normalize_path("clean\\a.png"), normalize_path("clean/a.png"))
        self.assertEqual(normalize_path("./clean/a.png"), normalize_path("clean/a.png"))
        self.assertEqual(
            normalize_path(str(self.root / "generated" / "clean" / "a.png")),
            normalize_path("clean/a.png"),
        )
        self.assertEqual(normalize_path("D:/repo/generated/clean/a.png"), "clean/a.png")

    def test_same_manifest_gives_same_fingerprint_and_content_change_changes_it(self):
        row = write_pair(self.root, "a")
        self.write_manifest([row])
        config = self.data_config()
        first = PairDataset.from_config(config)
        second = PairDataset.from_config(config)
        self.assertEqual(first.fingerprint(), second.fingerprint())

        reordered = {key: row[key] for key in reversed(list(row))}
        self.write_manifest([reordered])
        self.assertEqual(first.fingerprint(), PairDataset.from_config(config).fingerprint())

        changed = dict(row, source_id="src-changed")
        self.write_manifest([changed])
        changed_dataset = PairDataset.from_config(config)
        self.assertNotEqual(
            first.fingerprint()["dataset_manifest_hash"],
            changed_dataset.fingerprint()["dataset_manifest_hash"],
        )

    def test_split_and_preprocessing_changes_are_reflected(self):
        train_row = write_pair(self.root, "a")
        val_row = dict(train_row, split="val")
        config = self.data_config()
        train = pair_dataset_fingerprint([train_row, val_row], [train_row], config)
        val = pair_dataset_fingerprint([train_row, val_row], [val_row], self.data_config(split="val"))
        self.assertNotEqual(train["split_hash"], val["split_hash"])

        changed = dict(train_row, profile="v2", operations=["denoise", "sharpen"])
        updated = pair_dataset_fingerprint([changed], [changed], config)
        self.assertNotEqual(
            train["preprocessing_config_hash"],
            updated["preprocessing_config_hash"],
        )

    def test_same_fingerprint_resume_succeeds(self):
        config = self.training_config()
        dataset = SyntheticDataset(seed=11)
        first = Trainer(HKRNet(model_config()), config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)

        replica = Trainer(HKRNet(model_config()), config, dataset)
        info = replica.load(checkpoint)
        self.assertEqual(info["integrity_status"], "ok")
        payload = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        self.assertEqual(
            payload["integrity"],
            build_training_fingerprint(dataset, config),
        )

    def test_dataset_mismatch_is_rejected_before_restoring_parameters(self):
        config = self.training_config()
        dataset = SyntheticDataset(seed=11)
        first = Trainer(HKRNet(model_config()), config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)
        expected = [parameter.data.copy() for parameter in first.model.parameters()]

        other = SyntheticDataset(seed=99)
        replica = Trainer(HKRNet(model_config()), config, other)
        before = [parameter.data.copy() for parameter in replica.model.parameters()]
        with self.assertRaises(CheckpointIntegrityError) as raised:
            replica.load(checkpoint)
        self.assertEqual(raised.exception.reason, "mismatch")
        for prior, current in zip(before, replica.model.parameters()):
            np.testing.assert_array_equal(prior, current.data)
        for saved, current in zip(expected, replica.model.parameters()):
            self.assertFalse(np.array_equal(saved, current.data))

    def test_sampler_config_change_is_rejected(self):
        config = self.training_config()
        dataset = SyntheticDataset(seed=11)
        first = Trainer(HKRNet(model_config()), config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)

        changed = replace(config, patch_size=16)
        replica = Trainer(HKRNet(model_config()), changed, dataset)
        with self.assertRaises(CheckpointIntegrityError) as raised:
            replica.load(checkpoint)
        self.assertEqual(raised.exception.reason, "mismatch")

    def test_legacy_checkpoint_without_fingerprint_uses_explicit_policy(self):
        config = self.training_config()
        dataset = SyntheticDataset(seed=11)
        first = Trainer(HKRNet(model_config()), config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)
        payload = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        payload.pop("integrity", None)
        Path(checkpoint).write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaises(CheckpointIntegrityError) as raised:
            Trainer(HKRNet(model_config()), config, dataset).load(checkpoint)
        self.assertEqual(raised.exception.reason, "missing")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            replica = Trainer(HKRNet(model_config()), config, dataset)
            info = replica.load(checkpoint, integrity_policy="legacy")
        self.assertEqual(info["integrity_status"], "missing")
        self.assertTrue(any("CHECKPOINT_INTEGRITY_MISSING" in str(item.message) for item in caught))
        for left, right in zip(first.model.parameters(), replica.model.parameters()):
            np.testing.assert_array_equal(left.data, right.data)

    def test_pair_dataset_flow_through_trainer_detects_manifest_change(self):
        row = write_pair(self.root, "a")
        self.write_manifest([row])
        config = self.training_config(max_steps=1, checkpoint_interval=1)
        dataset = PairDataset.from_config(self.data_config())
        first = Trainer(HKRNet(model_config()), config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)

        payload = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        self.assertEqual(payload["integrity"]["dataset_kind"], "Phase2PairDataset")
        self.assertEqual(
            payload["integrity"]["dataset_manifest_hash"],
            dataset.fingerprint()["dataset_manifest_hash"],
        )
        replica = Trainer(HKRNet(model_config()), config, dataset)
        self.assertEqual(replica.load(checkpoint)["integrity_status"], "ok")

        self.write_manifest([dict(row, source_id="src-changed")])
        changed_dataset = PairDataset.from_config(self.data_config())
        with self.assertRaises(CheckpointIntegrityError) as raised:
            Trainer(HKRNet(model_config()), config, changed_dataset).load(checkpoint)
        self.assertEqual(raised.exception.reason, "mismatch")

    def test_direct_save_load_keeps_states_and_integrity(self):
        config = self.training_config()
        dataset = SyntheticDataset(seed=11)
        trainer = Trainer(HKRNet(model_config()), config, dataset)
        trainer.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)

        replica = Trainer(HKRNet(model_config()), config, dataset)
        info = load_checkpoint(
            checkpoint,
            model=replica.model,
            optimizer=replica.optimizer,
            expected_integrity=build_training_fingerprint(dataset, config),
        )
        self.assertEqual(info["integrity_status"], "ok")
        self.assertEqual(info["history"], trainer.history)
        self.assertEqual(info["step"], trainer.global_step)
        self.assertEqual(info["epoch"], trainer.epoch)
        for left, right in zip(trainer.model.parameters(), replica.model.parameters()):
            np.testing.assert_array_equal(left.data, right.data)
        original_state = trainer.optimizer.state_dict()["state"]
        restored_state = replica.optimizer.state_dict()["state"]
        self.assertEqual(
            [sorted(entry) for entry in restored_state],
            [sorted(entry) for entry in original_state],
        )
        restored_rng = restore_rng(np.random.default_rng(999), info["rng_state"])
        np.testing.assert_array_equal(trainer.rng.random(5), restored_rng.random(5))

    def test_strict_resume_regression_with_integrity_is_exact(self):
        config = self.training_config(max_steps=6, checkpoint_interval=1)
        dataset = SyntheticDataset(count=2, size=8, seed=23)
        first = Trainer(HKRNet(model_config()), config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.checkpoint_dir)

        second = Trainer(HKRNet(model_config()), config, dataset)
        info = second.load(checkpoint)
        self.assertEqual(info["integrity_status"], "ok")
        self.assertEqual(info["step"], 6)
        self.assertEqual(second.history, first.history)

        indices = [0, 1, 0]
        expected = [first.train_step(dataset[index]) for index in indices]
        actual = [second.train_step(dataset[index]) for index in indices]
        self.assertEqual(
            [record["loss"] for record in actual],
            [record["loss"] for record in expected],
        )
        for left, right in zip(first.model.parameters(), second.model.parameters()):
            np.testing.assert_array_equal(left.data, right.data)
        np.testing.assert_array_equal(first.rng.random(8), second.rng.random(8))


if __name__ == "__main__":
    unittest.main()
