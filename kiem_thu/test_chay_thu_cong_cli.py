import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ma_nguon.tien_ich_io import tai_anh, luu_anh

GOC_DU_AN = Path(__file__).resolve().parents[1]
KICH_BAN = GOC_DU_AN / "kich_ban" / "chay_thu_cong.py"


def _anh_chup_tong_hop():
    """Anh xam nho co gradient, mot hinh tron va luoi in tuan hoan."""
    yy, xx = np.mgrid[0:48, 0:48]
    co_so = 60 + 2.5 * xx + 1.0 * yy
    co_so[(yy - 24) ** 2 + (xx - 24) ** 2 < 100] += 50
    co_so += 12 * np.sin(2 * np.pi * xx / 4)
    xam = np.clip(co_so, 0, 255).astype(np.uint8)
    return np.dstack([xam] * 3)


def _chay(tham_so):
    return subprocess.run(
        [sys.executable, str(KICH_BAN), *tham_so],
        cwd=GOC_DU_AN, capture_output=True, text=True, timeout=300,
    )


def test_chay_thu_cong_cli_voi_net_va_buoc(tmp_path):
    nguon = tmp_path / "goc.png"
    luu_anh(nguon, _anh_chup_tong_hop())
    cac_net = tmp_path / "net.json"
    cac_net.write_text(json.dumps({"strokes": [
        {"rgb": [200, 120, 80], "width": 3, "points": [[5, 5], [40, 30]]},
        {"rgb": [40, 60, 120], "width": 3, "points": [[5, 40], [40, 42]]},
    ]}), encoding="utf-8")
    dau_ra = tmp_path / "ket_qua.png"
    thu_muc_cac_buoc = tmp_path / "stages"

    tien_trinh = _chay(["--input", str(nguon), "--output", str(dau_ra), "--strokes", str(cac_net),
                 "--upscale", "1", "--save-stages", str(thu_muc_cac_buoc)])

    assert tien_trinh.returncode == 0, tien_trinh.stderr
    ket_qua = tai_anh(dau_ra)
    assert ket_qua.shape == (48, 48, 3)
    for ten in ("gray", "fft", "denoise", "enhance", "colorize", "sharpen", "Tong", "So dinh pho FFT"):
        assert ten in tien_trinh.stdout
    da_luu = sorted(p.name for p in thu_muc_cac_buoc.glob("*.png"))
    assert da_luu[0] == "01_gray.png"
    assert any("colorize" in n for n in da_luu)
    assert not any("inpaint" in n for n in da_luu)


def test_chay_thu_cong_cli_khong_fft_tu_dong_va_anh(tmp_path):
    nguon = tmp_path / "goc.png"
    luu_anh(nguon, _anh_chup_tong_hop())
    dau_ra = tmp_path / "out.png"

    tien_trinh = _chay(["--input", str(nguon), "--output", str(dau_ra), "--no-fft",
                 "--auto-inpaint", "--upscale", "1"])

    assert tien_trinh.returncode == 0, tien_trinh.stderr
    assert tai_anh(dau_ra).shape[:2] == (48, 48)
    assert "fft " not in tien_trinh.stdout
    assert "inpaint" in tien_trinh.stdout
    assert "Ti le vung hong" in tien_trinh.stdout
