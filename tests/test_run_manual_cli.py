import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.io_utils import load_image, save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_manual.py"


def _synthetic_photo():
    """Anh xam nho co gradient, mot hinh tron va luoi in tuan hoan."""
    yy, xx = np.mgrid[0:48, 0:48]
    base = 60 + 2.5 * xx + 1.0 * yy
    base[(yy - 24) ** 2 + (xx - 24) ** 2 < 100] += 50
    base += 12 * np.sin(2 * np.pi * xx / 4)
    gray = np.clip(base, 0, 255).astype(np.uint8)
    return np.dstack([gray] * 3)


def _run(args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )


def test_run_manual_cli_with_strokes_and_stages(tmp_path):
    source = tmp_path / "goc.png"
    save_image(source, _synthetic_photo())
    strokes = tmp_path / "net.json"
    strokes.write_text(json.dumps({"strokes": [
        {"rgb": [200, 120, 80], "width": 3, "points": [[5, 5], [40, 30]]},
        {"rgb": [40, 60, 120], "width": 3, "points": [[5, 40], [40, 42]]},
    ]}), encoding="utf-8")
    output = tmp_path / "ket_qua.png"
    stages_dir = tmp_path / "stages"

    proc = _run(["--input", str(source), "--output", str(output), "--strokes", str(strokes),
                 "--upscale", "1", "--save-stages", str(stages_dir)])

    assert proc.returncode == 0, proc.stderr
    result = load_image(output)
    assert result.shape == (48, 48, 3)
    for name in ("gray", "fft", "denoise", "enhance", "colorize", "sharpen", "Tong", "So dinh pho FFT"):
        assert name in proc.stdout
    saved = sorted(p.name for p in stages_dir.glob("*.png"))
    assert saved[0] == "01_gray.png"
    assert any("colorize" in n for n in saved)
    assert not any("inpaint" in n for n in saved)


def test_run_manual_cli_no_fft_auto_inpaint(tmp_path):
    source = tmp_path / "goc.png"
    save_image(source, _synthetic_photo())
    output = tmp_path / "out.png"

    proc = _run(["--input", str(source), "--output", str(output), "--no-fft",
                 "--auto-inpaint", "--upscale", "1"])

    assert proc.returncode == 0, proc.stderr
    assert load_image(output).shape[:2] == (48, 48)
    assert "fft " not in proc.stdout
    assert "inpaint" in proc.stdout
    assert "Ti le vung hong" in proc.stdout
