import argparse
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from chung_cli import them_tham_so_xu_ly, cau_hinh_tu_tham_so
from ma_nguon.quy_trinh import phuc_che_anh


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(
        description="Phuc che di anh liet si / chien si",
    )
    bo_phan_tich.add_argument("--input", required=True, help="Duong dan anh goc")
    bo_phan_tich.add_argument("--output", required=True, help="Duong dan anh ket qua", dest="dau_ra")
    bo_phan_tich.add_argument(
        "--dpi",
        type=int,
        default=0,
        help="Xuat file in an voi DPI (vi du 300); 0 de tat",
    )
    bo_phan_tich.add_argument(
        "--icc-profile",
        default=None,
        help='Profile mau de nhung: "srgb", duong dan .icc/.icm, hoac bo trong', dest="ho_so_icc",
    )
    bo_phan_tich.add_argument(
        "--save-stages",
        default=None,
        help="Thu muc luu anh trung gian (input, preprocessed, ...)", dest="luu_cac_buoc",
    )
    bo_phan_tich.add_argument(
        "--write-metadata",
        action="store_true",
        help="Ghi sidecar JSON chua tham so va trang thai kiem duyet", dest="ghi_sieu_du_lieu",
    )
    bo_phan_tich.add_argument(
        "--metadata-status",
        choices=["draft", "reviewed", "approved"],
        default="draft",
        help="Trang thai kiem duyet ghi vao metadata", dest="trang_thai_sieu_du_lieu",
    )
    them_tham_so_xu_ly(bo_phan_tich)
    return bo_phan_tich


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)
    cau_hinh = cau_hinh_tu_tham_so(tham_so)

    try:
        ket_qua = phuc_che_anh(
            tham_so.input,
            tham_so.dau_ra,
            cau_hinh,
            dpi=tham_so.dpi,
            ghi_sieu_du_lieu=tham_so.ghi_sieu_du_lieu,
            trang_thai_sieu_du_lieu=tham_so.trang_thai_sieu_du_lieu,
            ho_so_icc=tham_so.ho_so_icc,
            thu_muc_cac_buoc=tham_so.luu_cac_buoc,
        )
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    chieu_cao, chieu_rong = ket_qua.shape[:2]
    print(f"Da luu: {tham_so.dau_ra}")
    print(f"Kich thuoc: {chieu_rong}x{chieu_cao}")
    if tham_so.dpi > 0:
        print(f"DPI: {tham_so.dpi} (kich thuoc in: {chieu_rong / tham_so.dpi:.1f} x {chieu_cao / tham_so.dpi:.1f} inch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(chinh())
