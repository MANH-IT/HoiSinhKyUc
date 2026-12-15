import argparse
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from nghien_cuu.huan_luyen.thi_nghiem import chay_qua_khop_rat_nho


def chinh():
    bo_phan_tich = argparse.ArgumentParser(
        description="Chay tiny-overfit synthetic de kiem chung HKR training engine."
    )
    bo_phan_tich.add_argument("--output-root", default="research_data/phase4", dest="goc_dau_ra")
    bo_phan_tich.add_argument("--report", default="docs/research/phase4_tiny_overfit.json", dest="bao_cao")
    bo_phan_tich.add_argument("--steps", type=int, default=40, dest="so_buoc")
    bo_phan_tich.add_argument("--seed", type=int, default=20261125)
    tham_so = bo_phan_tich.parse_args()

    bao_cao = chay_qua_khop_rat_nho(
        tham_so.goc_dau_ra,
        duong_dan_bao_cao=tham_so.bao_cao,
        so_buoc=tham_so.so_buoc,
        hat_giong=tham_so.seed,
    )
    huan_luyen = bao_cao["training"]
    tiep_tuc = bao_cao["resume"]
    print(f"Steps: {huan_luyen['steps']}")
    print(f"Loss: {huan_luyen['initial_loss']:.6f} -> {huan_luyen['final_loss']:.6f}")
    print(f"Parameters changed: {huan_luyen['parameters_changed']}")
    print(f"Checkpoints: {len(huan_luyen['checkpoints'])}")
    print(f"Resume exact: {tiep_tuc['restored_exactly']}")
    print(f"Report: {tham_so.bao_cao}")
    if not (
        huan_luyen["loss_decreased"]
        and huan_luyen["parameters_changed"]
        and huan_luyen["gradient_finite"]
        and tiep_tuc["restored_exactly"]
        and tiep_tuc["next_step_loss_match"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    chinh()
