import argparse
import json
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from nghien_cuu.bo_du_lieu import dung_manifest_nguon, sinh_bo_du_lieu, ghi_phan_tich
from nghien_cuu.bo_du_lieu.chia import chia_cac_nguon, ghi_cac_chia
from nghien_cuu.bo_du_lieu.kiem_dinh import xac_thuc_bo_du_lieu


def chinh():
    bo_phan_tich = argparse.ArgumentParser(
        description="Sinh cap clean/degraded tu ảnh nguon do nguoi dung cung cap."
    )
    bo_phan_tich.add_argument("--source-dir", required=True, dest="thu_muc_nguon")
    bo_phan_tich.add_argument("--output-root", default="research_data", dest="goc_dau_ra")
    bo_phan_tich.add_argument("--profile", default="moderate", dest="ho_so")
    bo_phan_tich.add_argument("--seed", type=int, default=20261125)
    bo_phan_tich.add_argument("--split", default="train")
    bo_phan_tich.add_argument("--start", type=int, default=0)
    bo_phan_tich.add_argument("--limit", type=int, default=8, dest="gioi_han")
    bo_phan_tich.add_argument("--append", action="store_true")
    bo_phan_tich.add_argument("--dataset-source", default="user-provided", dest="nguon_bo_du_lieu")
    bo_phan_tich.add_argument("--license", default="unknown", dest="giay_phep")
    bo_phan_tich.add_argument("--consent", default="unknown", dest="dong_y")
    bo_phan_tich.add_argument("--split-ratios", default=None, dest="chia_cac_ti_le")
    tham_so = bo_phan_tich.parse_args()

    cac_ti_le = json.loads(tham_so.chia_cac_ti_le) if tham_so.chia_cac_ti_le else None
    manifest, bao_cao, _, _ = dung_manifest_nguon(
        tham_so.thu_muc_nguon,
        tham_so.goc_dau_ra,
        nguon_bo_du_lieu=tham_so.nguon_bo_du_lieu,
        ten_giay_phep=tham_so.license,
        dong_y=tham_so.dong_y,
    )
    cac_chia, chia_sieu_du_lieu = chia_cac_nguon(
        manifest["sources"],
        hat_giong=tham_so.seed,
        cac_ti_le=cac_ti_le,
    )
    ghi_cac_chia(tham_so.goc_dau_ra, cac_chia, chia_sieu_du_lieu)
    cac_hang, _ = sinh_bo_du_lieu(
        manifest,
        tham_so.goc_dau_ra,
        cac_chia,
        ten_ho_so=tham_so.ho_so,
        hat_giong=tham_so.seed,
        chia=tham_so.split,
        bat_dau=tham_so.start,
        gioi_han=tham_so.gioi_han,
        noi_them=tham_so.append,
    )
    phan_tich = ghi_phan_tich(tham_so.goc_dau_ra)
    kiem_dinh = xac_thuc_bo_du_lieu(tham_so.goc_dau_ra)

    print(f"Anh nguon hop le: {bao_cao['valid']}/{bao_cao['found']}")
    print(f"Split: {chia_sieu_du_lieu['counts']} ({chia_sieu_du_lieu['note']})")
    print(f"Cap moi sinh: {len(cac_hang)}")
    print(f"Tong cap trong metadata: {phan_tich['counts']['generated_pairs']}")
    print(f"Validation: {'OK' if kiem_dinh['ok'] else 'FAIL'}")
    for loi in kiem_dinh["errors"][:10]:
        print(f"  ERROR: {loi}")
    for canh_bao in kiem_dinh["warnings"][:10]:
        print(f"  WARN: {canh_bao}")
    if not kiem_dinh["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    chinh()
