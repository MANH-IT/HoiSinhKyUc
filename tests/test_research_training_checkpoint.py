import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.models.hkr_net.architecture import HKRNet
from research.models.hkr_net.config import HKRNetConfig
from research.training.checkpoint import (
    CheckpointError,
    latest_checkpoint,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
)
from research.training.config import TrainingConfig
from research.training.optimizers import build_optimizer


def tiny_config(*, mask_aware: bool = True) -> HKRNetConfig:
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


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "checkpoint.json"
        self.training_config = TrainingConfig(run_id="checkpoint-test", patch_size=8)

    def tearDown(self):
        self.temp.cleanup()

    def _model_and_optimizer(self):
        model = HKRNet(tiny_config())
        optimizer = build_optimizer(model.parameters(), self.training_config.optimizer)
        return model, optimizer

    def test_round_trip_preserves_parameters_optimizer_and_rng(self):
        model, optimizer = self._model_and_optimizer()
        for parameter in model.parameters():
            parameter.grad = np.random.default_rng(3).random(parameter.shape).astype(np.float32)
        optimizer.step()
        original = [parameter.data.copy() for parameter in model.parameters()]
        rng_state = np.random.default_rng(11).bit_generator.state
        save_checkpoint(
            self.path,
            model=model,
            optimizer=optimizer,
            config=self.training_config,
            epoch=2,
            step=5,
            history=[{"loss": 0.5}],
            rng_state=rng_state,
            metadata={"run_id": "checkpoint-test"},
        )
        self.assertFalse((self.path.parent / (self.path.name + ".tmp")).exists())

        restored_model, restored_optimizer = self._model_and_optimizer()
        info = load_checkpoint(self.path, model=restored_model, optimizer=restored_optimizer)
        self.assertEqual(info["epoch"], 2)
        self.assertEqual(info["step"], 5)
        self.assertEqual(info["config"], self.training_config)
        self.assertEqual(info["metadata"], {"run_id": "checkpoint-test"})
        self.assertEqual(info["history"], [{"loss": 0.5}])
        for before, after in zip(original, restored_model.parameters()):
            np.testing.assert_array_equal(before, after.data)
        original_state = optimizer.state_dict()["state"]
        restored_state = restored_optimizer.state_dict()["state"]
        self.assertEqual([sorted(entry) for entry in restored_state], [sorted(entry) for entry in original_state])
        for before, after in zip(original_state, restored_state):
            for key, value in before.items():
                np.testing.assert_array_equal(after[key], value)
        before_draw = np.random.default_rng(11).random(3)
        after_draw = restore_rng(np.random.default_rng(99), info["rng_state"]).random(3)
        np.testing.assert_array_equal(before_draw, after_draw)

    def test_latest_checkpoint_selects_highest_step(self):
        directory = self.path.parent
        for step in (1, 10, 2):
            (directory / f"checkpoint-{step}.json").write_text("{}", encoding="utf-8")
        self.assertEqual(latest_checkpoint(directory).name, "checkpoint-10.json")
        self.assertIsNone(latest_checkpoint(directory / "missing"))

    def test_invalid_checkpoints_rejected(self):
        model, optimizer = self._model_and_optimizer()
        save_checkpoint(
            self.path,
            model=model,
            optimizer=optimizer,
            config=self.training_config,
            epoch=0,
            step=1,
            history=[],
        )
        payload = json.loads(self.path.read_text(encoding="utf-8"))

        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path.parent / "absent.json", model=model, optimizer=optimizer)

        payload["version"] = 999
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, model=model, optimizer=optimizer)

        payload["version"] = 1
        payload["model_config"] = tiny_config(mask_aware=False).to_dict()
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, model=model, optimizer=optimizer)

        payload["model_config"] = tiny_config().to_dict()
        payload["parameters"][0]["shape"] = [1, 2, 3, 4]
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, model=model, optimizer=optimizer)


if __name__ == "__main__":
    unittest.main()
