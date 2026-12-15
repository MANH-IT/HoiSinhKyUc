import argparse
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from nghien_cuu.bo_du_lieu.cau_hinh import CAC_THU_MUC_LUU_TRU, tao_luu_tru


def chinh():
    bo_phan_tich = argparse.ArgumentParser(
        description="Tao cau truc luu tru Phase 2 ma khong them du lieu."
    )
    bo_phan_tich.add_argument("--root", default="research_data")
    tham_so = bo_phan_tich.parse_args()

    thu_muc_goc = tao_luu_tru(tham_so.root)
    print(f"Da chuan bi: {thu_muc_goc}")
    for tuong_doi in CAC_THU_MUC_LUU_TRU:
        print(f"  {tuong_doi}")


if __name__ == "__main__":
    chinh()
