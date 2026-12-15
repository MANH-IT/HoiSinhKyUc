import argparse
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from chung_cli import them_tham_so_xu_ly, cau_hinh_tu_tham_so
from ma_nguon.lo import thu_thap_cac_anh, xu_ly_lo, ghi_bao_cao


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(
        description="Phuc che hang loat anh va xuat ban in",
    )
    bo_phan_tich.add_argument(
        "--input",
        required=True,
        help="Thu muc hoac mot file anh goc",
    )
    bo_phan_tich.add_argument(
        "--output",
        required=True,
        help="Thu muc chua anh ket qua", dest="dau_ra",
    )
    bo_phan_tich.add_argument(
        "--format",
        choices=["png", "tif", "jpg"],
        default="png",
        help="Dinh dang xuat (png/tif cho in an)",
    )
    bo_phan_tich.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI nhung vao file (mac dinh 300)",
    )
    bo_phan_tich.add_argument(
        "--recursive",
        action="store_true",
        help="Quet ca thu muc con", dest="de_quy",
    )
    bo_phan_tich.add_argument(
        "--skip-existing",
        action="store_true",
        help="Bo qua anh da co ket qua", dest="bo_qua_san_co",
    )
    bo_phan_tich.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Chi xu ly N anh dau tien (0 = tat ca)", dest="gioi_han",
    )
    bo_phan_tich.add_argument(
        "--report",
        default=None,
        help="Duong dan bao cao JSON (mac dinh <output>/report.json)", dest="bao_cao",
    )
    bo_phan_tich.add_argument(
        "--icc-profile",
        default=None,
        help='Profile mau de nhung: "srgb" hoac duong dan .icc/.icm', dest="ho_so_icc",
    )
    bo_phan_tich.add_argument(
        "--write-metadata",
        action="store_true",
        help="Ghi sidecar JSON cho tung anh", dest="ghi_sieu_du_lieu",
    )
    bo_phan_tich.add_argument(
        "--metadata-status",
        choices=["draft", "reviewed", "approved"],
        default="draft",
        help="Trang thai kiem duyet ghi vao metadata", dest="trang_thai_sieu_du_lieu",
    )
    them_tham_so_xu_ly(bo_phan_tich)
    return bo_phan_tich


def _in_an_tien_do(chi_so, tong, muc):
    trang_thai = muc["status"]
    danh_dau = {
        "ok": "OK",
        "skipped": "BO QUA",
        "error": "LOI",
    }.get(trang_thai, trang_thai)
    ten = Path(muc["input"]).name
    dong = f"[{chi_so}/{tong}] {danh_dau}: {ten}"
    if trang_thai == "error":
        dong += f" - {muc['error']}"
    print(dong)


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)

    duong_dan_dau_vao = Path(tham_so.input)
    thu_muc_dau_ra = Path(tham_so.dau_ra)
    try:
        cac_anh = thu_thap_cac_anh(duong_dan_dau_vao, de_quy=tham_so.de_quy)
    except Exception as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 1

    if tham_so.gioi_han and tham_so.gioi_han > 0:
        cac_anh = cac_anh[: tham_so.gioi_han]

    if not cac_anh:
        print("Khong tim thay anh nao de xu ly.", file=sys.stderr)
        return 1

    cau_hinh = cau_hinh_tu_tham_so(tham_so)
    goc_dau_vao = duong_dan_dau_vao if duong_dan_dau_vao.is_dir() else duong_dan_dau_vao.parent

    cac_ket_qua = xu_ly_lo(
        cac_anh,
        thu_muc_dau_ra,
        cau_hinh,
        dinh_dang=tham_so.format,
        dpi=tham_so.dpi,
        ho_so_icc=tham_so.ho_so_icc,
        goc_dau_vao=goc_dau_vao,
        bo_qua_san_co=tham_so.bo_qua_san_co,
        ghi_sieu_du_lieu=tham_so.ghi_sieu_du_lieu,
        trang_thai_sieu_du_lieu=tham_so.trang_thai_sieu_du_lieu,
        tren_tien_do=_in_an_tien_do,
    )

    duong_dan_bao_cao = (
        Path(tham_so.bao_cao)
        if tham_so.bao_cao
        else thu_muc_dau_ra / "report.json"
    )
    bao_cao = ghi_bao_cao(cac_ket_qua, duong_dan_bao_cao)

    print("-" * 50)
    print(
        f"Tong: {bao_cao['count']} | OK: {bao_cao['ok']} | "
        f"Loi: {bao_cao['failed']} | Bo qua: {bao_cao['skipped']}"
    )
    print(f"Bao cao: {duong_dan_bao_cao}")
    return 0 if bao_cao["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(chinh())
