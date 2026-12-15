import argparse
import json
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

from ma_nguon.sieu_du_lieu import (
    TRANG_THAI_DA_DUYET,
    NHAP_TRANG_THAI,
    TRANG_THAI_DA_XEM_XET,
    cho_xu_ly_danh_sach,
    doc_tep_kem,
    cap_nhat_trang_thai,
    xac_minh_nguon,
)


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(
        description="Xem va cap nhat metadata/kiem duyet anh phuc che",
    )
    bo_phan_tich_con = bo_phan_tich.add_subparsers(dest="command", required=True)

    hien = bo_phan_tich_con.add_parser("show", help="Hien metadata cua mot anh")
    hien.add_argument("image", help="Duong dan anh ket qua")

    xac_minh = bo_phan_tich_con.add_parser(
        "verify",
        help="Kiem tra anh goc co khop hash trong metadata",
    )
    xac_minh.add_argument("image", help="Duong dan anh ket qua")
    xac_minh.add_argument("--source", required=True, help="Anh goc", dest="nguon")

    duyet = bo_phan_tich_con.add_parser(
        "approve",
        help="Danh dau anh da kiem duyet",
    )
    duyet.add_argument("image", help="Duong dan anh ket qua")
    duyet.add_argument(
        "--status",
        choices=[NHAP_TRANG_THAI, TRANG_THAI_DA_XEM_XET, TRANG_THAI_DA_DUYET],
        default=TRANG_THAI_DA_DUYET,
    )
    duyet.add_argument("--reviewer", default=None, dest="nguoi_duyet")
    duyet.add_argument("--notes", default=None, dest="ghi_chu")

    cho_xu_ly = bo_phan_tich_con.add_parser(
        "pending",
        help="Liet ke anh chua duyet trong thu muc",
    )
    cho_xu_ly.add_argument("thu_muc", help="Thu muc chua anh ket qua")

    return bo_phan_tich


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)

    if tham_so.command == "show":
        ban_ghi = doc_tep_kem(tham_so.image)
        if ban_ghi is None:
            print("Khong co metadata.", file=sys.stderr)
            return 1
        print(json.dumps(ban_ghi, ensure_ascii=False, indent=2))
        return 0

    if tham_so.command == "verify":
        ban_ghi = doc_tep_kem(tham_so.image)
        if ban_ghi is None:
            print("Khong co metadata.", file=sys.stderr)
            return 1
        ok = xac_minh_nguon(ban_ghi, tham_so.nguon)
        print("KHOP" if ok else "KHONG KHOP")
        return 0 if ok else 1

    if tham_so.command == "approve":
        try:
            cap_nhat_trang_thai(
                tham_so.image,
                tham_so.status,
                nguoi_duyet=tham_so.nguoi_duyet,
                ghi_chu=tham_so.ghi_chu,
            )
        except Exception as exc:
            print(f"Loi: {exc}", file=sys.stderr)
            return 1
        print(f"Da cap nhat: {tham_so.image} -> {tham_so.status}")
        return 0

    if tham_so.command == "pending":
        cac_muc = cho_xu_ly_danh_sach(tham_so.thu_muc)
        if not cac_muc:
            print("Khong co anh nao cho duyet.")
            return 0
        for anh, trang_thai in cac_muc:
            print(f"{trang_thai}: {anh}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(chinh())
