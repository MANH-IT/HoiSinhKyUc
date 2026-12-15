"""Minimal deterministic training loop for the NumPy HKR-Net."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.loi import Tensor
from nghien_cuu.huan_luyen.diem_luu import tai_diem_luu, phuc_che_bo_sinh_ngau_nhien, luu_diem_luu
from nghien_cuu.huan_luyen.cau_hinh import CauHinhHuanLuyen
from nghien_cuu.huan_luyen.dau_van_tay import dung_dau_van_tay_huan_luyen
from nghien_cuu.huan_luyen.ham_mat_mat import mat_mat_tai_tao_nhan_biet_mat_na
from nghien_cuu.huan_luyen.cac_bo_toi_uu import (
    dung_bo_toi_uu,
    kep_chuan_hoa_dao_ham,
    chuan_hoa_dao_ham_toan_cuc,
)
from nghien_cuu.huan_luyen.bo_lay_mau_manh import BoLayMauManh, gom_cac_manh


class BoGhiLogChiSoDo:
    """Append one JSON line per logged step so a resumed run keeps history."""

    def __init__(self, duong_dan) -> None:
        self.path = Path(duong_dan)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, ban_ghi: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as xu_ly:
            xu_ly.write(json.dumps(ban_ghi, ensure_ascii=False) + "\n")

    def count(self) -> int:
        if not self.path.is_file():
            return 0
        return sum(1 for dong in self.path.read_text(encoding="utf-8").splitlines() if dong.strip())


class BoHuanLuyen:
    """Train a HKR-Net on validated LQ/GT/mask pairs."""

    def __init__(self, mo_hinh, cau_hinh: CauHinhHuanLuyen, bo_du_lieu, *, bo_toi_uu=None, bo_lay_mau=None) -> None:
        if len(bo_du_lieu) < 1:
            raise ValueError("dataset rong")
        self.model = mo_hinh
        self.config = cau_hinh
        self.bo_du_lieu = bo_du_lieu
        self.bo_toi_uu = bo_toi_uu if bo_toi_uu is not None else dung_bo_toi_uu(
            mo_hinh.parameters(), cau_hinh.bo_toi_uu
        )
        self.bo_lay_mau = bo_lay_mau if bo_lay_mau is not None else BoLayMauManh(cau_hinh.kich_thuoc_manh)
        self.bo_sinh_ngau_nhien = np.random.default_rng(cau_hinh.seed)
        self.ky = 0
        self.buoc_nhay_toan_cuc = 0
        self.lich_su: list = []
        self.mat_mat_tot_nhat = float("inf")
        self.thu_muc_diem_luu = Path(cau_hinh.thu_muc_diem_luu)
        self.bo_ghi_log = BoGhiLogChiSoDo(self.thu_muc_diem_luu / f"{cau_hinh.chay_id}-metrics.jsonl")

    def _du_lieu_goi_toan_ven(self) -> Dict[str, Any]:
        return dung_dau_van_tay_huan_luyen(self.bo_du_lieu, self.config, bo_lay_mau=self.bo_lay_mau)

    def _lo(self, phan_tu: Dict[str, Any]):
        cac_manh = [
            self.bo_lay_mau.sample(
                phan_tu["lq"],
                phan_tu["gt"],
                phan_tu["mask"],
                self.bo_sinh_ngau_nhien,
                co_dinh=self.config.manh_co_dinh,
            )
            for _ in range(self.config.kich_thuoc_lo)
        ]
        chat_luong_thap = Tensor(gom_cac_manh([manh[0] for manh in cac_manh]))
        chuan = gom_cac_manh([manh[1] for manh in cac_manh])
        mat_na = Tensor(gom_cac_manh([manh[2] for manh in cac_manh]))
        return chat_luong_thap, chuan, mat_na

    def buoc_nhay_huan_luyen(self, phan_tu: Dict[str, Any]) -> Dict[str, Any]:
        """Run one forward/backward/update and return its metrics."""

        chat_luong_thap, chuan, mat_na = self._lo(phan_tu)
        self.model.zero_grad()
        ket_qua_du_doan = self.model.forward(chat_luong_thap, mat_na=mat_na if self.model.config.nhan_biet_mat_na else None)
        mat_mat = mat_mat_tai_tao_nhan_biet_mat_na(
            ket_qua_du_doan,
            chuan,
            mat_na.data,
            trong_so_l1=self.config.mat_mat.trong_so_l1,
            trong_so_mse=self.config.mat_mat.trong_so_mse,
            trong_so_co_mat_na=self.config.mat_mat.trong_so_co_mat_na,
            trong_so_khong_mat_na=self.config.mat_mat.trong_so_khong_mat_na,
            nguong_hu_hai=self.config.mat_mat.nguong_hu_hai,
        )
        mat_mat.backward()
        cac_tham_so = self.model.parameters()
        chuan_hoa_gradient = chuan_hoa_dao_ham_toan_cuc(cac_tham_so)
        if self.config.kep_gradient is not None:
            chuan_hoa_gradient = kep_chuan_hoa_dao_ham(cac_tham_so, self.config.kep_gradient)
        self.bo_toi_uu.step()
        self.buoc_nhay_toan_cuc += 1
        ban_ghi = {
            "epoch": self.ky,
            "step": self.buoc_nhay_toan_cuc,
            "sample_id": phan_tu.get("sample_id", "unknown"),
            "loss": float(mat_mat.data),
            "grad_norm": chuan_hoa_gradient,
            "masked_count": int(mat_mat.masked_count),
            "unmasked_count": int(mat_mat.unmasked_count),
            "mask_fallback": dict(mat_mat.mask_fallback),
        }
        self.mat_mat_tot_nhat = min(self.mat_mat_tot_nhat, ban_ghi["loss"])
        return ban_ghi

    def _ban_ghi(self, ban_ghi: Dict[str, Any]) -> None:
        self.lich_su.append(dict(ban_ghi))
        if self.buoc_nhay_toan_cuc % self.config.khoang_ghi_log == 0:
            self.bo_ghi_log.log(ban_ghi)

    def luu_diem_luu(self, ban_ghi: Optional[Dict[str, Any]] = None) -> Path:
        """Write a checkpoint for the current step and return its path."""

        if ban_ghi is None:
            if not self.lich_su:
                raise ValueError("chua co step nao de luu checkpoint")
            ban_ghi = self.lich_su[-1]
        duong_dan = self.thu_muc_diem_luu / f"checkpoint-{self.buoc_nhay_toan_cuc}.json"
        return luu_diem_luu(
            duong_dan,
            mo_hinh=self.model,
            bo_toi_uu=self.bo_toi_uu,
            cau_hinh=self.config,
            ky=self.ky,
            buoc_nhay=self.buoc_nhay_toan_cuc,
            lich_su=self.lich_su,
            trang_thai_bo_sinh_ngau_nhien=self.bo_sinh_ngau_nhien.bit_generator.state,
            sieu_du_lieu={"run_id": self.config.chay_id, "last_loss": ban_ghi["loss"]},
            toan_ven=self._du_lieu_goi_toan_ven(),
        )

    def train(self, *, so_buoc_toi_da: Optional[int] = None) -> Sequence[Dict[str, Any]]:
        """Train until config epochs or an explicit absolute step target."""

        muc_tieu = self.config.so_buoc_toi_da if so_buoc_toi_da is None else so_buoc_toi_da
        if muc_tieu is not None:
            muc_tieu = int(muc_tieu)
            if muc_tieu <= 0:
                raise ValueError("max_steps phai lon hon 0")
            if self.buoc_nhay_toan_cuc >= muc_tieu:
                return self.lich_su
        while True:
            if muc_tieu is not None and self.buoc_nhay_toan_cuc >= muc_tieu:
                break
            if muc_tieu is None and self.ky >= self.config.so_ky:
                break
            for chi_so in self.bo_sinh_ngau_nhien.permutation(len(self.bo_du_lieu)):
                ban_ghi = self.buoc_nhay_huan_luyen(self.bo_du_lieu[int(chi_so)])
                self._ban_ghi(ban_ghi)
                if self.buoc_nhay_toan_cuc % self.config.khoang_diem_luu == 0:
                    self.luu_diem_luu(ban_ghi)
                if muc_tieu is not None and self.buoc_nhay_toan_cuc >= muc_tieu:
                    return self.lich_su
            self.ky += 1
        return self.lich_su

    def load(self, duong_dan, *, chinh_sach_toan_ven: str = "strict") -> Dict[str, Any]:
        """Restore parameters, optimiser state, counters and RNG."""

        thong_tin = tai_diem_luu(
            duong_dan,
            mo_hinh=self.model,
            bo_toi_uu=self.bo_toi_uu,
            toan_ven_ky_vong=self._du_lieu_goi_toan_ven(),
            chinh_sach_toan_ven=chinh_sach_toan_ven,
        )
        if thong_tin["config"] != self.config:
            raise ValueError("config checkpoint khong khop trainer hien tai")
        phuc_che_bo_sinh_ngau_nhien(self.bo_sinh_ngau_nhien, thong_tin["rng_state"])
        self.ky = thong_tin["epoch"]
        self.buoc_nhay_toan_cuc = thong_tin["step"]
        self.lich_su = list(thong_tin["history"])
        if self.lich_su:
            self.mat_mat_tot_nhat = min(float(ban_ghi["loss"]) for ban_ghi in self.lich_su)
        return thong_tin

    def tom_tat(self) -> Dict[str, Any]:
        return {
            "run_id": self.config.chay_id,
            "epoch": self.ky,
            "step": self.buoc_nhay_toan_cuc,
            "best_loss": self.mat_mat_tot_nhat,
            "metrics_lines": self.bo_ghi_log.count(),
            "checkpoint_dir": str(self.thu_muc_diem_luu),
        }
