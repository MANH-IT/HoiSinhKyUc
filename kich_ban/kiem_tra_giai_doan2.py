import argparse
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from nghien_cuu.bo_du_lieu.truc_quan_hoa import dung_cac_trang_kiem_tra


def chinh():
    bo_phan_tich = argparse.ArgumentParser(
        description="Xuat anh so sanh clean/degraded/mask de kiem tra truc quan."
    )
    bo_phan_tich.add_argument("--output-root", default="research_data", dest="goc_dau_ra")
    bo_phan_tich.add_argument("--limit", type=int, default=8, dest="gioi_han")
    tham_so = bo_phan_tich.parse_args()

    cac_duong_dan = dung_cac_trang_kiem_tra(tham_so.goc_dau_ra, gioi_han=tham_so.gioi_han)
    if not cac_duong_dan:
        print("Khong co sample de hien thi")
        return
    print(f"Da xuat {len(cac_duong_dan)} comparison sheet")
    for duong_dan in cac_duong_dan[:10]:
        print(f"  {duong_dan}")


if __name__ == "__main__":
    chinh()
