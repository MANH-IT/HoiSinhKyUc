import argparse
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from ma_nguon.tien_ich_io import tai_anh
from ma_nguon.cac_chi_so_do import danh_gia
from ma_nguon.chat_luong import phan_tich, bao_cao_dinh_dang


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(
        description="So sanh chi so chat luong anh truoc / sau phuc che",
    )
    bo_phan_tich.add_argument("--before", required=True, help="Anh goc", dest="truoc")
    bo_phan_tich.add_argument("--after", required=True, help="Anh sau phuc che", dest="sau")
    bo_phan_tich.add_argument(
        "--reference",
        default=None,
        help="Anh sach de tinh PSNR/SSIM (tuy chon)", dest="tham_chieu",
    )
    return bo_phan_tich


def _dinh_dang(gia_tri):
    if gia_tri is None:
        return "-"
    if isinstance(gia_tri, float) and gia_tri == float("inf"):
        return "inf"
    return f"{gia_tri:.2f}"


def cac_chi_so_do_dinh_dang(truoc, sau):
    cac_dong = [
        f"{'Metric':<22}{'Before':>14}{'After':>14}",
        "-" * 50,
        f"{'PSNR (dB)':<22}{_dinh_dang(truoc['psnr']):>14}"
        f"{_dinh_dang(sau['psnr']):>14}",
        f"{'SSIM':<22}{_dinh_dang(truoc['ssim']):>14}{_dinh_dang(sau['ssim']):>14}",
        f"{'Entropy':<22}{_dinh_dang(truoc['entropy']):>14}"
        f"{_dinh_dang(sau['entropy']):>14}",
    ]
    return "\n".join(cac_dong)


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)

    try:
        truoc_anh = tai_anh(tham_so.truoc)
        sau_anh = tai_anh(tham_so.sau)
        anh_tham_chieu = (
            tai_anh(tham_so.tham_chieu) if tham_so.tham_chieu else None
        )
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    truoc = phan_tich(truoc_anh)
    sau = phan_tich(sau_anh)
    print(bao_cao_dinh_dang(truoc, sau))

    if anh_tham_chieu is not None:
        if anh_tham_chieu.shape != truoc_anh.shape:
            print(
                "Bo qua PSNR/SSIM: kich thuoc anh tham chieu khong khop.",
                file=sys.stderr,
            )
        else:
            print()
            print("So voi anh tham chieu:")
            print(
                cac_chi_so_do_dinh_dang(
                    danh_gia(anh_tham_chieu, truoc_anh),
                    danh_gia(anh_tham_chieu, sau_anh),
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(chinh())
