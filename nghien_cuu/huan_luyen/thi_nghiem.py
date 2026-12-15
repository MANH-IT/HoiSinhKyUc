"""Synthetic tiny-overfit experiment used as Phase 4 acceptance evidence."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from nghien_cuu.bo_du_lieu.manifest import ghi_json, bay_gio_utc
from nghien_cuu.mo_hinh.hkr_net.kien_truc import HKRNet
from nghien_cuu.mo_hinh.hkr_net.cau_hinh import CauHinhHkrnet
from nghien_cuu.mo_hinh.hkr_net.loi import so_luong_cac_tham_so
from nghien_cuu.huan_luyen.cau_hinh import CauHinhMatMat, CauHinhBoToiUu, CauHinhHuanLuyen
from nghien_cuu.huan_luyen.bo_huan_luyen import BoHuanLuyen


@dataclass(frozen=True)
class BoDuLieuQuaKhopTongHop:
    """One deterministic RGB pair with a rectangular damaged region."""

    size: int = 32
    seed: int = 20261125

    def __post_init__(self) -> None:
        if int(self.size) < 8:
            raise ValueError("size phai toi thieu 8")
        cac_hang, cac_cot_luoi = np.indices((int(self.size), int(self.size)), dtype=np.float32)
        sach = np.stack(
            (
                cac_hang * (255.0 / max(1, self.size - 1)),
                cac_cot_luoi * (255.0 / max(1, self.size - 1)),
                ((cac_hang + cac_cot_luoi) / 2.0),
            ),
            axis=-1,
        ).astype(np.uint8)
        bo_sinh_ngau_nhien = np.random.default_rng(self.seed)
        bi_suy_giam = np.clip(
            sach.astype(np.float32) + bo_sinh_ngau_nhien.normal(0.0, 12.0, sach.shape), 0.0, 255.0
        ).astype(np.uint8)
        mat_na = np.zeros(sach.shape[:2], dtype=np.uint8)
        le = max(2, self.size // 8)
        bi_suy_giam[le:-le, le:-le] = 255
        mat_na[le:-le, le:-le] = 255
        object.__setattr__(self, "_item", {
            "sample_id": "synthetic-tiny-overfit",
            "source_id": "synthetic",
            "license": "synthetic",
            "consent": "not-applicable",
            "split": "train",
            "lq": bi_suy_giam,
            "gt": sach,
            "mask": mat_na.astype(np.float32) / 255.0,
        })

    def __len__(self) -> int:
        return 1

    def __getitem__(self, chi_so: int) -> Dict[str, Any]:
        if int(chi_so) != 0:
            raise IndexError(chi_so)
        return dict(self._item)


def cau_hinh_mo_hinh_qua_khop_rat_nho(hat_giong: int = 20261125) -> CauHinhHkrnet:
    return CauHinhHkrnet(
        cac_kenh_co_so=4,
        cac_muc_do=1,
        cac_khoi_bo_ma_hoa=(0,),
        cac_khoi_bo_giai_ma=(0,),
        cac_khoi_nut_that=0,
        dung_chu_y=False,
        nhan_biet_mat_na=True,
        kich_thuoc_nhan=3,
        seed=hat_giong,
    )


def cau_hinh_huan_luyen_qua_khop_rat_nho(
    thu_muc_diem_luu: Path,
    *,
    chay_id: str,
    so_buoc: int,
    hat_giong: int = 20261125,
) -> CauHinhHuanLuyen:
    return CauHinhHuanLuyen(
        chay_id=chay_id,
        seed=hat_giong,
        so_ky=1,
        kich_thuoc_lo=1,
        kich_thuoc_manh=32,
        so_buoc_toi_da=so_buoc,
        khoang_diem_luu=max(1, so_buoc // 4),
        khoang_ghi_log=1,
        kep_gradient=1.0,
        manh_co_dinh=True,
        thu_muc_diem_luu=str(thu_muc_diem_luu),
        bo_toi_uu=CauHinhBoToiUu(name="adam", ti_le_hoc=0.02),
        mat_mat=CauHinhMatMat(
            trong_so_l1=1.0,
            trong_so_mse=0.0,
            trong_so_co_mat_na=1.0,
            trong_so_khong_mat_na=0.25,
            nguong_hu_hai=0.5,
        ),
    )


def chay_qua_khop_rat_nho(
    goc_dau_ra,
    *,
    duong_dan_bao_cao=None,
    so_buoc: int = 40,
    hat_giong: int = 20261125,
) -> Dict[str, Any]:
    """Train, checkpoint, restore, and write a JSON evidence file."""

    thu_muc_goc = Path(goc_dau_ra)
    chay_id = f"tiny-overfit-synthetic-{hat_giong}"
    thu_muc_diem_luu = thu_muc_goc / "checkpoints" / chay_id
    thu_muc_diem_luu.mkdir(parents=True, exist_ok=True)
    bo_du_lieu = BoDuLieuQuaKhopTongHop(seed=hat_giong)
    cau_hinh_mo_hinh = cau_hinh_mo_hinh_qua_khop_rat_nho(hat_giong=hat_giong)
    cau_hinh = cau_hinh_huan_luyen_qua_khop_rat_nho(thu_muc_diem_luu, chay_id=chay_id, so_buoc=so_buoc, hat_giong=hat_giong)
    mo_hinh = HKRNet(cau_hinh_mo_hinh)
    cac_tham_so_ban_dau = [tham_so_don.data.copy() for tham_so_don in mo_hinh.parameters()]
    bo_huan_luyen = BoHuanLuyen(mo_hinh, cau_hinh, bo_du_lieu)
    lich_su = bo_huan_luyen.train()
    diem_luu_cuoi = bo_huan_luyen.luu_diem_luu()

    da_doi = any(
        not np.array_equal(truoc, sau.data)
        for truoc, sau in zip(cac_tham_so_ban_dau, mo_hinh.parameters())
    )
    ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh), cau_hinh, bo_du_lieu)
    ban_sao.load(diem_luu_cuoi)
    chinh_xac_da_phuc_che = all(
        np.array_equal(trai.data, phai.data)
        for trai, phai in zip(mo_hinh.parameters(), ban_sao.model.parameters())
    )
    cac_chi_so_do_goc = bo_huan_luyen.buoc_nhay_huan_luyen(bo_du_lieu[0])
    cac_chi_so_do_tiep_tuc = ban_sao.buoc_nhay_huan_luyen(bo_du_lieu[0])
    cac_khop_buoc_nhay_tiep_tuc = cac_chi_so_do_goc["loss"] == cac_chi_so_do_tiep_tuc["loss"]

    cac_diem_luu: List[str] = sorted(duong_dan.name for duong_dan in thu_muc_diem_luu.glob("checkpoint-*.json"))
    bao_cao = {
        "experiment": "phase4_tiny_overfit",
        "created_at": bay_gio_utc(),
        "data": {
            "source": "synthetic",
            "personal_data": False,
            "sample_id": bo_du_lieu[0]["sample_id"],
            "size": bo_du_lieu.size,
            "seed": hat_giong,
            "mask_convention": "0=intact, 255=damaged",
        },
        "model": {
            "parameters": so_luong_cac_tham_so(mo_hinh),
            "config": cau_hinh_mo_hinh.to_dict(),
        },
        "training": {
            "run_id": chay_id,
            "steps": len(lich_su),
            "initial_loss": lich_su[0]["loss"],
            "final_loss": lich_su[-1]["loss"],
            "best_loss": bo_huan_luyen.mat_mat_tot_nhat,
            "loss_decreased": lich_su[-1]["loss"] < lich_su[0]["loss"],
            "parameters_changed": da_doi,
            "gradient_finite": all(np.isfinite(ban_ghi["grad_norm"]) for ban_ghi in lich_su),
            "fixed_patch": cau_hinh.manh_co_dinh,
            "checkpoints": cac_diem_luu,
            "metrics_file": str(bo_huan_luyen.bo_ghi_log.path),
        },
        "resume": {
            "checkpoint": str(diem_luu_cuoi),
            "restored_exactly": chinh_xac_da_phuc_che,
            "next_step_loss_match": cac_khop_buoc_nhay_tiep_tuc,
        },
    }
    if duong_dan_bao_cao is not None:
        dich = Path(duong_dan_bao_cao)
        dich.parent.mkdir(parents=True, exist_ok=True)
        ghi_json(dich, bao_cao)
    return bao_cao


if __name__ == "__main__":
    raise SystemExit("Dung kich_ban/qua_khop_rat_nho_giai_doan4.py de chay thi nghiem.")
