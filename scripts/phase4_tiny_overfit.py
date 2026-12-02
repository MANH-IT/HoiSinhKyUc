import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.training.experiment import run_tiny_overfit


def main():
    parser = argparse.ArgumentParser(
        description="Chay tiny-overfit synthetic de kiem chung HKR training engine."
    )
    parser.add_argument("--output-root", default="research_data/phase4")
    parser.add_argument("--report", default="docs/research/phase4_tiny_overfit.json")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()

    report = run_tiny_overfit(
        args.output_root,
        report_path=args.report,
        steps=args.steps,
        seed=args.seed,
    )
    training = report["training"]
    resume = report["resume"]
    print(f"Steps: {training['steps']}")
    print(f"Loss: {training['initial_loss']:.6f} -> {training['final_loss']:.6f}")
    print(f"Parameters changed: {training['parameters_changed']}")
    print(f"Checkpoints: {len(training['checkpoints'])}")
    print(f"Resume exact: {resume['restored_exactly']}")
    print(f"Report: {args.report}")
    if not (
        training["loss_decreased"]
        and training["parameters_changed"]
        and training["gradient_finite"]
        and resume["restored_exactly"]
        and resume["next_step_loss_match"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
