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

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

import numpy as np

from nghien_cuu.mo_hinh.hkr_net import HKRNet, CauHinhHkrnet, tom_tat_mo_hinh


def ms_trung_vi(ham, lap_lai):
    cac_thoi_gian = []
    for _ in range(lap_lai):
        da_bat_dau = time.perf_counter()
        ham()
        cac_thoi_gian.append((time.perf_counter() - da_bat_dau) * 1000.0)
    return round(float(np.median(cac_thoi_gian)), 4)


def ten_gpu():
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        ket_qua = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return ket_qua.stdout.strip() or None
    except Exception:
        return None


def chinh():
    bo_phan_tich = argparse.ArgumentParser()
    bo_phan_tich.add_argument("--output", default="docs/research/phase3_benchmark.json", dest="dau_ra")
    bo_phan_tich.add_argument("--repeat", type=int, default=3)
    bo_phan_tich.add_argument("--seed", type=int, default=20261125)
    tham_so = bo_phan_tich.parse_args()
    if tham_so.repeat < 1:
        raise ValueError("repeat phai lon hon 0")

    cau_hinh = CauHinhHkrnet(seed=tham_so.seed)
    mo_hinh = HKRNet(cau_hinh)
    tom_tat = tom_tat_mo_hinh(mo_hinh, hinh_dang_dau_vao=(1, 3, 64, 64))
    cac_chay_forward = []
    for hinh_dang in ((1, 3, 64, 64), (1, 3, 128, 128)):
        anh = np.random.default_rng(tham_so.seed).random(hinh_dang).astype(np.float32)
        tracemalloc.start()
        thoi_luong = ms_trung_vi(lambda: mo_hinh.forward(anh), tham_so.repeat)
        _, dinh = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dau_ra = mo_hinh.forward(anh)
        cac_chay_forward.append(
            {
                "shape": list(hinh_dang),
                "median_ms": thoi_luong,
                "peak_mib": round(dinh / (1024.0 * 1024.0), 3),
                "output_min": round(float(dau_ra.data.min()), 6),
                "output_max": round(float(dau_ra.data.max()), 6),
                "finite": bool(np.isfinite(dau_ra.data).all()),
            }
        )

    cau_hinh_nho = CauHinhHkrnet(
        cac_kenh_co_so=4,
        cac_muc_do=1,
        cac_khoi_bo_ma_hoa=(0,),
        cac_khoi_bo_giai_ma=(0,),
        cac_khoi_nut_that=0,
        dung_chu_y=False,
        ti_le_phan_du=0.1,
        seed=tham_so.seed,
    )
    mo_hinh_nho = HKRNet(cau_hinh_nho)
    anh_nho = np.random.default_rng(tham_so.seed + 1).random((1, 3, 32, 32)).astype(np.float32)

    def mot_lan_lan_truyen_nguoc():
        mo_hinh_nho.zero_grad()
        mo_hinh_nho.forward(anh_nho).mean().backward()

    tracemalloc.start()
    ms_lan_truyen_nguoc = ms_trung_vi(mot_lan_lan_truyen_nguoc, tham_so.repeat)
    _, dinh_lan_truyen_nguoc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    toi_da_gradient = [float(np.abs(tham_so_don.grad).max()) for tham_so_don in mo_hinh_nho.parameters()]

    san_co_torch = importlib.util.find_spec("torch") is not None
    tao_tac = {
        "scope": "Phase 3 CPU-only architecture smoke and timing; no training and no restoration quality claim",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_available": san_co_torch,
            "torchvision_available": importlib.util.find_spec("torchvision") is not None,
            "cuda_runtime_available": False,
            "nvidia_smi": ten_gpu(),
            "engine": "nghien_cuu.mo_hinh.hkr_net, pure NumPy autograd",
        },
        "config": cau_hinh.to_dict(),
        "summary": tom_tat,
        "forward_runs": cac_chay_forward,
        "backward_smoke": {
            "shape": [1, 3, 32, 32],
            "config": cau_hinh_nho.to_dict(),
            "median_ms": ms_lan_truyen_nguoc,
            "peak_mib": round(dinh_lan_truyen_nguoc / (1024.0 * 1024.0), 3),
            "gradient_finite": bool(all(np.isfinite(gia_tri) for gia_tri in toi_da_gradient)),
            "gradient_nonzero": bool(any(gia_tri > 0.0 for gia_tri in toi_da_gradient)),
            "max_gradient": round(max(toi_da_gradient), 6),
        },
        "checks": {
            "all_forward_finite": bool(all(chay["finite"] for chay in cac_chay_forward)),
            "all_output_in_range": bool(
                all(chay["output_min"] >= 0.0 and chay["output_max"] <= 1.0 for chay in cac_chay_forward)
            ),
            "validation_ok": bool(
                all(chay["finite"] for chay in cac_chay_forward)
                and any(gia_tri > 0.0 for gia_tri in toi_da_gradient)
            ),
        },
        "notes": [
            "GPU hardware exists but PyTorch is not installed, so CUDA runtime was not exercised.",
            "Timings are CPU-only medians on this machine and are not model quality metrics.",
            "No optimizer step was run; backward is only a gradient validity smoke test.",
        ],
    }

    duong_dan_dau_ra = Path(tham_so.dau_ra)
    duong_dan_dau_ra.parent.mkdir(parents=True, exist_ok=True)
    duong_dan_dau_ra.write_text(json.dumps(tao_tac, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Da luu benchmark: {duong_dan_dau_ra}")
    print(f"Validation: {tao_tac['checks']['validation_ok']}")
    print(f"Parameters: {tom_tat['parameters']}")


if __name__ == "__main__":
    chinh()
