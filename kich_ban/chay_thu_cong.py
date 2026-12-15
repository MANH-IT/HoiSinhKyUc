"""CLI chay pipeline phuc che 7 buoc khong AI (ma_nguon.quy_trinh_thu_cong.phuc_che_thu_cong).

Vi du:
    python kich_ban/chay_thu_cong.py --input data/samples/chan_dung_goc.png \
        --output data/output/ket_qua.png --strokes cau_hinh/net_vi_du.json \
        --save-stages data/output/stages
"""

import argparse
import sys
from pathlib import Path

import numpy as np

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from ma_nguon.to_mau_thu_cong import tai_cac_net
from ma_nguon.tien_ich_io import tai_anh, luu_anh
from ma_nguon.quy_trinh_thu_cong import CauHinhThuCong, phuc_che_thu_cong

# Thu tu cac buoc khi in bang va luu anh trung gian.
THU_TU_BUOC = [
    "gray", "fft", "denoise", "defect_mask", "inpaint", "enhance",
    "scribbles", "scribble_mask", "colorize", "upscale", "sharpen",
]


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(description="Phuc che 7 buoc khong AI (thuat toan tu cai dat)")
    bo_phan_tich.add_argument("--input", required=True, help="Duong dan anh goc")
    bo_phan_tich.add_argument("--output", required=True, help="Duong dan anh ket qua", dest="dau_ra")
    bo_phan_tich.add_argument("--strokes", default=None, help="File JSON net mau goi y (tuy chon)", dest="cac_net")
    bo_phan_tich.add_argument("--no-fft", action="store_true", help="Tat buoc khu luoi in bang FFT notch", dest="fft_khong")
    bo_phan_tich.add_argument("--auto-inpaint", action="store_true",
                        help="Tu phat hien va va vet hong (mask tu dong co the bao nham)", dest="va_anh_tu_dong")
    bo_phan_tich.add_argument("--upscale", type=int, choices=[1, 2], default=2, help="He so phong to IBP", dest="phong_to")
    bo_phan_tich.add_argument("--save-stages", default=None, help="Thu muc luu anh tung buoc", dest="luu_cac_buoc")
    return bo_phan_tich


def cau_hinh_tu_tham_so(tham_so):
    return CauHinhThuCong(
        fft_notch=not tham_so.fft_khong,
        va_anh_tu_dong=tham_so.va_anh_tu_dong,
        phong_to=tham_so.phong_to,
        cac_net=tai_cac_net(tham_so.cac_net) if tham_so.cac_net else [],
    )


def buoc_sang_anh(gia_tri):
    """Chuyen gia tri trung gian (anh uint8 hoac mask bool) thanh anh ghi duoc."""
    mang = np.asarray(gia_tri)
    if mang.dtype == bool:
        return mang.astype(np.uint8) * 255
    return np.clip(mang, 0, 255).astype(np.uint8)


def luu_cac_buoc(cac_buoc, thu_muc):
    thu_muc = Path(thu_muc)
    da_luu = []
    cac_ten = [n for n in THU_TU_BUOC if n in cac_buoc]
    for chi_so, ten in enumerate(cac_ten, start=1):
        duong_dan = luu_anh(thu_muc / f"{chi_so:02d}_{ten}.png", buoc_sang_anh(cac_buoc[ten]))
        da_luu.append(duong_dan)
    return da_luu


def thoi_gian_dinh_dang(thoi_gian):
    chieu_rong = max(len(ten) for ten in thoi_gian) if thoi_gian else 4
    cac_dong = [f"{'Buoc':<{chieu_rong}}  {'Thoi gian (ms)':>14}", "-" * (chieu_rong + 16)]
    for ten, ms in thoi_gian.items():
        cac_dong.append(f"{ten:<{chieu_rong}}  {ms:>14.1f}")
    cac_dong.append("-" * (chieu_rong + 16))
    cac_dong.append(f"{'Tong':<{chieu_rong}}  {sum(thoi_gian.values()):>14.1f}")
    return "\n".join(cac_dong)


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)
    anh = tai_anh(tham_so.input)
    ket_qua, cac_buoc, thoi_gian = phuc_che_thu_cong(anh, cau_hinh_tu_tham_so(tham_so))
    dau_ra = luu_anh(tham_so.dau_ra, ket_qua)

    print(thoi_gian_dinh_dang(thoi_gian))
    thong_tin = cac_buoc.get("info", {})
    print(f"So dinh pho FFT: {thong_tin.get('fft_peaks', 0)}")
    if "defect_mask" in cac_buoc:
        print(f"Ti le vung hong: {thong_tin.get('defect_ratio', 0.0):.2%}")
    print(f"Da luu ket qua: {dau_ra}")
    if tham_so.luu_cac_buoc:
        da_luu = luu_cac_buoc(cac_buoc, tham_so.luu_cac_buoc)
        print(f"Da luu {len(da_luu)} anh trung gian vao: {tham_so.luu_cac_buoc}")
    return 0


if __name__ == "__main__":
    sys.exit(chinh())
