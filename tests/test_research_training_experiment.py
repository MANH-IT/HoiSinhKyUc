import json
import tempfile
import unittest
from pathlib import Path

from research.training.experiment import (
    SyntheticOverfitDataset,
    run_tiny_overfit,
    tiny_overfit_model_config,
)


class ExperimentTests(unittest.TestCase):
    def test_tiny_overfit_produces_real_learning_and_resume_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "report.json"
            report = run_tiny_overfit(root, report_path=report_path, steps=12)
            training = report["training"]
            resume = report["resume"]
            self.assertEqual(report["experiment"], "phase4_tiny_overfit")
            self.assertEqual(training["steps"], 12)
            self.assertTrue(training["loss_decreased"])
            self.assertTrue(training["parameters_changed"])
            self.assertTrue(training["gradient_finite"])
            self.assertEqual(len(training["checkpoints"]), 4)
            self.assertTrue(resume["restored_exactly"])
            self.assertTrue(resume["next_step_loss_match"])
            self.assertTrue(Path(resume["checkpoint"]).is_file())
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["training"]["steps"], 12)

    def test_dataset_and_model_config_are_deterministic(self):
        first = SyntheticOverfitDataset(seed=11)
        second = SyntheticOverfitDataset(seed=11)
        for key in ("lq", "gt", "mask"):
            self.assertEqual(first[0][key].shape, second[0][key].shape)
        self.assertTrue((first[0]["gt"] == second[0]["gt"]).all())
        self.assertTrue((first[0]["mask"] == second[0]["mask"]).all())
        self.assertEqual(tiny_overfit_model_config(3), tiny_overfit_model_config(3))
        with self.assertRaises(ValueError):
            SyntheticOverfitDataset(size=4)


if __name__ == "__main__":
    unittest.main()
