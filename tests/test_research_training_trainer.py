import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.models.hkr_net.architecture import HKRNet
from research.models.hkr_net.config import HKRNetConfig
from research.training.checkpoint import latest_checkpoint
from research.training.config import LossConfig, OptimizerConfig, TrainingConfig
from research.training.trainer import Trainer


class SyntheticDataset:
    def __init__(self, count=2, size=16, seed=4):
        rng = np.random.default_rng(seed)
        self.items = []
        for index in range(count):
            gt = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            lq = np.clip(gt.astype(np.int16) + rng.integers(-20, 21, (size, size, 3)), 0, 255).astype(np.uint8)
            mask = np.zeros((size, size), np.uint8)
            mask[3:8, 4:10] = 255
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


def model_config(*, mask_aware: bool = True) -> HKRNetConfig:
    return HKRNetConfig(
        base_channels=2,
        levels=1,
        encoder_blocks=(0,),
        decoder_blocks=(0,),
        bottleneck_blocks=0,
        use_attention=False,
        mask_aware=mask_aware,
        kernel_size=3,
        seed=7,
    )


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, **kwargs) -> TrainingConfig:
        defaults = {
            "run_id": "trainer-test",
            "seed": 3,
            "epochs": 1,
            "batch_size": 1,
            "patch_size": 8,
            "checkpoint_dir": str(self.root),
            "optimizer": OptimizerConfig(name="adam", learning_rate=0.05),
            "loss": LossConfig(l1_weight=1.0, mse_weight=0.0, masked_weight=1.0, unmasked_weight=0.0),
        }
        defaults.update(kwargs)
        return TrainingConfig(**defaults)

    def test_training_updates_parameters_and_reduces_loss(self):
        model = HKRNet(model_config())
        before = [parameter.data.copy() for parameter in model.parameters()]
        trainer = Trainer(model, self.config(), SyntheticDataset())
        history = trainer.train(max_steps=6)
        self.assertEqual(len(history), 6)
        self.assertLess(history[-1]["loss"], history[0]["loss"])
        self.assertTrue(all(np.isfinite(record["grad_norm"]) for record in history))
        self.assertTrue(any(not np.array_equal(old, new) for old, new in zip(before, model.parameters())))
        self.assertEqual(trainer.summary()["step"], 6)
        self.assertEqual(trainer.logger.count(), 6)

    def test_fixed_patch_and_gradient_clipping_are_applied(self):
        config = self.config(fixed_patch=True, gradient_clip=0.01, max_steps=2)
        trainer = Trainer(HKRNet(model_config()), config, SyntheticDataset())
        history = trainer.train()
        self.assertEqual(len(history), 2)
        self.assertTrue(all(record["grad_norm"] > 0.0 for record in history))
        self.assertEqual(len(trainer.logger.path.read_text(encoding="utf-8").splitlines()), 2)

    def test_resume_reproduces_next_step_exactly(self):
        config = self.config(max_steps=2, checkpoint_interval=1, fixed_patch=True)
        dataset = SyntheticDataset()
        first_model = HKRNet(model_config())
        first = Trainer(first_model, config, dataset)
        first.train()
        checkpoint = latest_checkpoint(self.root)

        second_model = HKRNet(model_config())
        second = Trainer(second_model, config, dataset)
        info = second.load(checkpoint)
        self.assertEqual(info["step"], 2)

        next_item = dataset[0]
        expected = first.train_step(next_item)
        actual = second.train_step(next_item)
        self.assertEqual(actual["loss"], expected["loss"])
        for left, right in zip(first_model.parameters(), second_model.parameters()):
            np.testing.assert_array_equal(left.data, right.data)

    def test_model_without_mask_aware_still_uses_mask_for_loss_weighting(self):
        config = self.config(max_steps=2)
        trainer = Trainer(HKRNet(model_config(mask_aware=False)), config, SyntheticDataset())
        history = trainer.train()
        self.assertEqual(len(history), 2)
        self.assertGreater(history[0]["masked_count"], 0)

    def test_empty_dataset_and_bad_step_target_rejected(self):
        with self.assertRaises(ValueError):
            Trainer(HKRNet(model_config()), self.config(), SyntheticDataset(count=0))
        trainer = Trainer(HKRNet(model_config()), self.config(), SyntheticDataset())
        with self.assertRaises(ValueError):
            trainer.train(max_steps=0)


if __name__ == "__main__":
    unittest.main()
