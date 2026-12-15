import argparse
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from ma_nguon.danh_gia import (
    cac_phuong_phap_mac_dinh,
    markdown_va_anh_dinh_dang,
    markdown_dinh_dang,
    cac_phuong_phap_va_anh,
    chay_danh_gia,
    chay_danh_gia_va_anh,
    ghi_csv,
    ghi_markdown_va_anh,
)


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(
        description=(
            "Benchmark phuc che anh: tao suy giam tong hop tu anh sach, "
            "chay tung phuong phap va do PSNR/SSIM/thoi gian"
        ),
    )
    bo_phan_tich.add_argument(
        "--input",
        default="data/input",
        help="Thu muc hoac mot file anh sach (mac dinh data/input)",
    )
    bo_phan_tich.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Chi dung N anh dau tien (0 = tat ca)", dest="gioi_han",
    )
    bo_phan_tich.add_argument(
        "--recursive",
        action="store_true",
        help="Quet ca thu muc con", dest="de_quy",
    )
    bo_phan_tich.add_argument(
        "--max-size",
        type=int,
        default=512,
        help="Thu nho canh dai ve toi da N pixel (0 = giu nguyen)", dest="kich_thuoc_toi_da",
    )
    bo_phan_tich.add_argument(
        "--methods",
        default=None,
        help="Danh sach phuong phap, ngan cach dau phay (mac dinh tat ca)", dest="cac_phuong_phap",
    )
    bo_phan_tich.add_argument("--seed", type=int, default=0, help="Seed tao nhieu")
    bo_phan_tich.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="So lan chay moi phuong phap de lay trung vi thoi gian",
    )
    bo_phan_tich.add_argument(
        "--blur-sigma",
        type=float,
        default=1.2,
        help="Do mo Gaussian khi tao suy giam (0 = tat)", dest="sigma_lam_mo",
    )
    bo_phan_tich.add_argument(
        "--noise-sigma",
        type=float,
        default=12.0,
        help="Do lech chuan nhieu khi tao suy giam (0 = tat)", dest="sigma_nhieu",
    )
    bo_phan_tich.add_argument(
        "--contrast",
        type=float,
        default=0.7,
        help="He so tuong phan khi tao suy giam (1 = giu nguyen)", dest="tuong_phan",
    )
    bo_phan_tich.add_argument(
        "--brightness",
        type=float,
        default=-10.0,
        help="Do dich sang khi tao suy giam", dest="do_sang",
    )
    bo_phan_tich.add_argument(
        "--output",
        default="data/output/benchmark",
        help="Thu muc chua metrics.csv va report.md", dest="dau_ra",
    )
    bo_phan_tich.add_argument(
        "--inpaint",
        action="store_true",
        help="Chay benchmark 5 phuong phap inpaint va luu inpaint.md", dest="va_anh",
    )
    return bo_phan_tich


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)

    if tham_so.va_anh:
        cac_phuong_phap = None
        if tham_so.cac_phuong_phap:
            cac_phuong_phap = [ten.strip() for ten in tham_so.cac_phuong_phap.split(",") if ten.strip()]
            khong_ro = [ten for ten in cac_phuong_phap if ten not in cac_phuong_phap_va_anh()]
            if khong_ro:
                print(
                    f"Loi: phuong phap khong ho tro: {', '.join(khong_ro)}",
                    file=sys.stderr,
                )
                return 1
        try:
            tom_tat = chay_danh_gia_va_anh(
                tham_so.input,
                cac_phuong_phap=cac_phuong_phap,
                hat_giong=tham_so.seed,
                lap_lai=tham_so.repeat,
                gioi_han=tham_so.gioi_han,
                de_quy=tham_so.de_quy,
                kich_thuoc_toi_da=tham_so.kich_thuoc_toi_da,
            )
        except Exception as exc:
            print(f"Loi: {exc}", file=sys.stderr)
            return 1

        bang = markdown_va_anh_dinh_dang(tom_tat)
        print(bang)
        thu_muc_dau_ra = Path(tham_so.dau_ra)
        duong_dan_bao_cao = ghi_markdown_va_anh(thu_muc_dau_ra / "inpaint.md", tom_tat)
        print()
        print(f"Da luu bao cao: {duong_dan_bao_cao}")
        return 0

    cac_phuong_phap = None
    if tham_so.cac_phuong_phap:
        cac_phuong_phap = [ten.strip() for ten in tham_so.cac_phuong_phap.split(",") if ten.strip()]
        khong_ro = [ten for ten in cac_phuong_phap if ten not in cac_phuong_phap_mac_dinh()]
        if khong_ro:
            print(
                f"Loi: phuong phap khong ho tro: {', '.join(khong_ro)}",
                file=sys.stderr,
            )
            return 1

    lam_suy_giam_tham_so = {
        "blur_sigma": tham_so.sigma_lam_mo,
        "noise_sigma": tham_so.sigma_nhieu,
        "contrast": tham_so.tuong_phan,
        "brightness": tham_so.do_sang,
    }

    try:
        tom_tat = chay_danh_gia(
            tham_so.input,
            cac_phuong_phap=cac_phuong_phap,
            hat_giong=tham_so.seed,
            lap_lai=tham_so.repeat,
            gioi_han=tham_so.gioi_han,
            de_quy=tham_so.de_quy,
            kich_thuoc_toi_da=tham_so.kich_thuoc_toi_da,
            lam_suy_giam_tham_so=lam_suy_giam_tham_so,
        )
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    bang = markdown_dinh_dang(tom_tat)
    print(bang)

    thu_muc_dau_ra = Path(tham_so.dau_ra)
    thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)
    duong_dan_csv = ghi_csv(thu_muc_dau_ra / "metrics.csv", tom_tat)
    duong_dan_bao_cao = thu_muc_dau_ra / "report.md"
    duong_dan_bao_cao.write_text(bang + "\n", encoding="utf-8")

    print()
    print(f"Da luu CSV: {duong_dan_csv}")
    print(f"Da luu bao cao: {duong_dan_bao_cao}")
    return 0


if __name__ == "__main__":
    raise SystemExit(chinh())
