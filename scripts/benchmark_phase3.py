import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from research.models.hkr_net import HKRNet, HKRNetConfig, model_summary


def median_ms(function, repeat):
    timings = []
    for _ in range(repeat):
        started = time.perf_counter()
        function()
        timings.append((time.perf_counter() - started) * 1000.0)
    return round(float(np.median(timings)), 4)


def gpu_name():
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="docs/research/phase3_benchmark.json")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    if args.repeat < 1:
        raise ValueError("repeat phai lon hon 0")

    config = HKRNetConfig(seed=args.seed)
    model = HKRNet(config)
    summary = model_summary(model, input_shape=(1, 3, 64, 64))
    forward_runs = []
    for shape in ((1, 3, 64, 64), (1, 3, 128, 128)):
        image = np.random.default_rng(args.seed).random(shape).astype(np.float32)
        tracemalloc.start()
        duration = median_ms(lambda: model.forward(image), args.repeat)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        output = model.forward(image)
        forward_runs.append(
            {
                "shape": list(shape),
                "median_ms": duration,
                "peak_mib": round(peak / (1024.0 * 1024.0), 3),
                "output_min": round(float(output.data.min()), 6),
                "output_max": round(float(output.data.max()), 6),
                "finite": bool(np.isfinite(output.data).all()),
            }
        )

    small_config = HKRNetConfig(
        base_channels=4,
        levels=1,
        encoder_blocks=(0,),
        decoder_blocks=(0,),
        bottleneck_blocks=0,
        use_attention=False,
        residual_scale=0.1,
        seed=args.seed,
    )
    small_model = HKRNet(small_config)
    small_image = np.random.default_rng(args.seed + 1).random((1, 3, 32, 32)).astype(np.float32)

    def backward_once():
        small_model.zero_grad()
        small_model.forward(small_image).mean().backward()

    tracemalloc.start()
    backward_ms = median_ms(backward_once, args.repeat)
    _, backward_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gradient_max = [float(np.abs(parameter.grad).max()) for parameter in small_model.parameters()]

    torch_available = importlib.util.find_spec("torch") is not None
    artifact = {
        "scope": "Phase 3 CPU-only architecture smoke and timing; no training and no restoration quality claim",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_available": torch_available,
            "torchvision_available": importlib.util.find_spec("torchvision") is not None,
            "cuda_runtime_available": False,
            "nvidia_smi": gpu_name(),
            "engine": "research.models.hkr_net, pure NumPy autograd",
        },
        "config": config.to_dict(),
        "summary": summary,
        "forward_runs": forward_runs,
        "backward_smoke": {
            "shape": [1, 3, 32, 32],
            "config": small_config.to_dict(),
            "median_ms": backward_ms,
            "peak_mib": round(backward_peak / (1024.0 * 1024.0), 3),
            "gradient_finite": bool(all(np.isfinite(value) for value in gradient_max)),
            "gradient_nonzero": bool(any(value > 0.0 for value in gradient_max)),
            "max_gradient": round(max(gradient_max), 6),
        },
        "checks": {
            "all_forward_finite": bool(all(run["finite"] for run in forward_runs)),
            "all_output_in_range": bool(
                all(run["output_min"] >= 0.0 and run["output_max"] <= 1.0 for run in forward_runs)
            ),
            "validation_ok": bool(
                all(run["finite"] for run in forward_runs)
                and any(value > 0.0 for value in gradient_max)
            ),
        },
        "notes": [
            "GPU hardware exists but PyTorch is not installed, so CUDA runtime was not exercised.",
            "Timings are CPU-only medians on this machine and are not model quality metrics.",
            "No optimizer step was run; backward is only a gradient validity smoke test.",
        ],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Da luu benchmark: {output_path}")
    print(f"Validation: {artifact['checks']['validation_ok']}")
    print(f"Parameters: {summary['parameters']}")


if __name__ == "__main__":
    main()
