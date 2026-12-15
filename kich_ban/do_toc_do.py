"""Do toc do cac buoc nang trong pipeline khong AI (trung vi N lan).

Do tren data/samples/chan_dung_goc.png:
  - lam_mo_gauss_thuc 7x7 (sigma 1) tren anh xam va anh 3 kenh
  - IBP x2, 10 vong (anh xam; anh mau = 3 kenh rieng nhu pipeline)
  - tong thoi gian pipeline qua CLI kich_ban/chay_thu_cong.py (anh mau + net mau)

    python kich_ban/do_toc_do.py [--repeat 5] [--output ket_qua.json]
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from ma_nguon import dip
from ma_nguon.bo_loc_thu_cong import sang_xam
from ma_nguon.tien_ich_io import tai_anh
from ma_nguon.sieu_phan_giai_thu_cong import phong_to_ibp

MAU = GOC_DU_AN / "data" / "samples" / "chan_dung_goc.png"
CAC_NET = GOC_DU_AN / "cau_hinh" / "net_vi_du.json"


def ms_trung_vi(ham, lap_lai):
    ham()  # khoi dong
    cac_thoi_gian = []
    for _ in range(lap_lai):
        bat_dau = time.perf_counter()
        ham()
        cac_thoi_gian.append((time.perf_counter() - bat_dau) * 1000.0)
    return statistics.median(cac_thoi_gian)


def ms_tong_quy_trinh(lap_lai, dau_ra):
    cac_tong = []
    for _ in range(lap_lai):
        dau_ra_chuan = subprocess.run(
            [sys.executable, str(GOC_DU_AN / "kich_ban" / "chay_thu_cong.py"), "--input", str(MAU),
             "--output", str(dau_ra), "--strokes", str(CAC_NET)],
            capture_output=True, text=True, check=True,
        ).stdout
        cac_tong.append(float(re.search(r"Tong\s+([\d.]+)", dau_ra_chuan).group(1)))
    return statistics.median(cac_tong)


def chinh(doi_so=None):
    bo_phan_tich = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    bo_phan_tich.add_argument("--repeat", type=int, default=5)
    bo_phan_tich.add_argument("--output", default=None, help="Ghi ket qua JSON (tuy chon)", dest="dau_ra")
    tham_so = bo_phan_tich.parse_args(doi_so)

    anh = tai_anh(MAU)
    xam = sang_xam(anh)
    cac_ket_qua = {
        "gauss7_gray_ms": ms_trung_vi(lambda: dip.lam_mo_gauss_thuc(xam.astype(float), 7, 1.0), tham_so.repeat),
        "gauss7_bgr_ms": ms_trung_vi(lambda: dip.lam_mo_gauss_thuc(anh.astype(float), 7, 1.0), tham_so.repeat),
        "ibp_x2_gray_ms": ms_trung_vi(lambda: phong_to_ibp(xam, 2, 10), tham_so.repeat),
        "ibp_x2_bgr_ms": ms_trung_vi(lambda: [phong_to_ibp(anh[:, :, c], 2, 10) for c in range(3)], tham_so.repeat),
    }
    tam = GOC_DU_AN / "data" / "output" / "_bench_speed.png"
    cac_ket_qua["pipeline_total_ms"] = ms_tong_quy_trinh(tham_so.repeat, tam)
    tam.unlink(missing_ok=True)

    chieu_rong = max(map(len, cac_ket_qua))
    for ten, gia_tri in cac_ket_qua.items():
        print(f"{ten:<{chieu_rong}}  {gia_tri:>10.1f}")
    if tham_so.dau_ra:
        Path(tham_so.dau_ra).write_text(json.dumps(cac_ket_qua, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(chinh())
