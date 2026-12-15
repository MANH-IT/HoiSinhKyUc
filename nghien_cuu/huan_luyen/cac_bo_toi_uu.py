"""Minimal SGD and Adam optimisers for the NumPy autograd Tensor."""

from typing import Any, Dict, List, Sequence

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.loi import ThamSo
from nghien_cuu.huan_luyen.cau_hinh import CauHinhBoToiUu

PHIEN_BAN_TRANG_THAI = 1


class LoiBoToiUu(ValueError):
    """Raised for invalid gradients or incompatible optimiser state."""


class BoToiUu:
    """Base class that updates every trainable parameter in order."""

    name = "base"

    def __init__(self, cac_tham_so: Sequence[ThamSo], cau_hinh: CauHinhBoToiUu) -> None:
        if cau_hinh.ten_da_chuan_hoa != self.name:
            raise LoiBoToiUu(f"config optimizer khong khop: {cau_hinh.name}")
        self.parameters = list(cac_tham_so)
        if not self.parameters:
            raise LoiBoToiUu("danh sach parameter rong")
        for tham_so_don in self.parameters:
            if not isinstance(tham_so_don, ThamSo):
                raise TypeError("optimizer chi nhan Parameter")
            if not tham_so_don.requires_grad:
                raise LoiBoToiUu("parameter khong yeu cau gradient")
        self.config = cau_hinh
        self.state: List[Dict[str, Any]] = self._trang_thai_ban_dau()

    def _trang_thai_ban_dau(self) -> List[Dict[str, Any]]:
        return [{} for _ in self.parameters]

    def _xac_thuc_gradient(self, tham_so_don: ThamSo, gradient: np.ndarray) -> np.ndarray:
        cac_gia_tri = np.asarray(gradient, dtype=np.float64)
        if cac_gia_tri.shape != tham_so_don.shape:
            raise LoiBoToiUu("gradient khong khop shape cua parameter")
        if not np.isfinite(cac_gia_tri).all():
            raise LoiBoToiUu("gradient chua NaN hoac Inf")
        return cac_gia_tri

    def step(self) -> int:
        """Apply one update to all parameters and return the update count."""

        raise NotImplementedError

    def state_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable snapshot of all optimiser state."""

        tuan_tu_hoa = []
        for phan_tu in self.state:
            tuan_tu_hoa.append(
                {khoa: (gia_tri.tolist() if isinstance(gia_tri, np.ndarray) else gia_tri) for khoa, gia_tri in phan_tu.items()}
            )
        return {
            "version": PHIEN_BAN_TRANG_THAI,
            "name": self.name,
            "config": self.config.to_dict(),
            "state": tuan_tu_hoa,
        }

    def load_state_dict(self, du_lieu_goi: Dict[str, Any]) -> None:
        """Restore optimiser state after schema and shape validation."""

        if not isinstance(du_lieu_goi, dict):
            raise LoiBoToiUu("optimizer state phai la dict")
        if du_lieu_goi.get("version") != PHIEN_BAN_TRANG_THAI:
            raise LoiBoToiUu("phien ban optimizer state khong tuong thich")
        if du_lieu_goi.get("name") != self.name:
            raise LoiBoToiUu("ten optimizer trong state khong khop")
        if CauHinhBoToiUu.from_dict(du_lieu_goi.get("config", {})) != self.config:
            raise LoiBoToiUu("config optimizer trong state khong khop")
        cac_muc = du_lieu_goi.get("state")
        if not isinstance(cac_muc, list) or len(cac_muc) != len(self.parameters):
            raise LoiBoToiUu("so luong state khong khop so luong parameter")
        da_phuc_che = []
        for tham_so_don, muc in zip(self.parameters, cac_muc):
            if not isinstance(muc, dict):
                raise LoiBoToiUu("state cua parameter phai la dict")
            da_phuc_che.append(
                {
                    khoa: np.asarray(gia_tri, dtype=np.float64).reshape(tham_so_don.shape)
                    if isinstance(gia_tri, list)
                    else int(gia_tri)
                    for khoa, gia_tri in muc.items()
                }
            )
        self.state = da_phuc_che


class SGD(BoToiUu):
    """Plain SGD with optional classical momentum."""

    name = "sgd"

    def step(self) -> int:
        ti_le_hoc = self.config.ti_le_hoc
        dong_luong = self.config.dong_luong
        suy_giam = self.config.suy_giam_trong_so
        for chi_so, tham_so_don in enumerate(self.parameters):
            gradient = self._xac_thuc_gradient(tham_so_don, tham_so_don.grad)
            cac_gia_tri = tham_so_don.data.astype(np.float64, copy=True)
            if suy_giam > 0.0:
                cac_gia_tri -= ti_le_hoc * suy_giam * cac_gia_tri
            if dong_luong > 0.0:
                van_toc = self.state[chi_so].setdefault(
                    "velocity", np.zeros(tham_so_don.shape, dtype=np.float64)
                )
                van_toc = np.asarray(van_toc, dtype=np.float64)
                van_toc *= dong_luong
                van_toc += gradient
                self.state[chi_so]["velocity"] = van_toc
                cac_gia_tri -= ti_le_hoc * van_toc
            else:
                cac_gia_tri -= ti_le_hoc * gradient
            tham_so_don.data[...] = cac_gia_tri.astype(np.float32)
        return len(self.parameters)


class Adam(BoToiUu):
    """Adam with bias correction and decoupled weight decay."""

    name = "adam"

    def step(self) -> int:
        ti_le_hoc = self.config.ti_le_hoc
        beta1 = self.config.beta1
        beta2 = self.config.beta2
        epsilon = self.config.epsilon
        suy_giam = self.config.suy_giam_trong_so
        for chi_so, tham_so_don in enumerate(self.parameters):
            gradient = self._xac_thuc_gradient(tham_so_don, tham_so_don.grad)
            muc = self.state[chi_so]
            dau_tien = np.asarray(muc.setdefault("m", np.zeros(tham_so_don.shape, dtype=np.float64)), dtype=np.float64)
            thu_hai = np.asarray(muc.setdefault("v", np.zeros(tham_so_don.shape, dtype=np.float64)), dtype=np.float64)
            chi_so_buoc_nhay = int(muc.get("step", 0)) + 1
            dau_tien *= beta1
            dau_tien += (1.0 - beta1) * gradient
            thu_hai *= beta2
            thu_hai += (1.0 - beta2) * gradient * gradient
            dau_tien_da_hieu_chinh = dau_tien / (1.0 - beta1 ** chi_so_buoc_nhay)
            thu_hai_da_hieu_chinh = thu_hai / (1.0 - beta2 ** chi_so_buoc_nhay)
            cac_gia_tri = tham_so_don.data.astype(np.float64, copy=True)
            if suy_giam > 0.0:
                cac_gia_tri -= ti_le_hoc * suy_giam * cac_gia_tri
            cac_gia_tri -= ti_le_hoc * dau_tien_da_hieu_chinh / (np.sqrt(thu_hai_da_hieu_chinh) + epsilon)
            muc["m"] = dau_tien
            muc["v"] = thu_hai
            muc["step"] = chi_so_buoc_nhay
            tham_so_don.data[...] = cac_gia_tri.astype(np.float32)
        return len(self.parameters)


def dung_bo_toi_uu(cac_tham_so: Sequence[ThamSo], cau_hinh: CauHinhBoToiUu) -> BoToiUu:
    """Create the optimiser selected by ``config``."""

    if cau_hinh.ten_da_chuan_hoa == "sgd":
        return SGD(cac_tham_so, cau_hinh)
    if cau_hinh.ten_da_chuan_hoa == "adam":
        return Adam(cac_tham_so, cau_hinh)
    raise LoiBoToiUu(f"optimizer khong duoc ho tro: {cau_hinh.name}")


def _cac_gradient_hop_le(cac_tham_so: Sequence[ThamSo]) -> List[np.ndarray]:
    cac_gradient = []
    for tham_so_don in cac_tham_so:
        gradient = np.asarray(tham_so_don.grad, dtype=np.float64)
        if gradient.shape != tham_so_don.shape or not np.isfinite(gradient).all():
            raise LoiBoToiUu("gradient khong hop le")
        cac_gradient.append(gradient)
    return cac_gradient


def chuan_hoa_dao_ham_toan_cuc(cac_tham_so: Sequence[ThamSo]) -> float:
    """Return the global L2 norm of all current gradients."""

    cac_gradient = _cac_gradient_hop_le(cac_tham_so)
    return float(np.sqrt(sum(float(np.sum(gia_tri * gia_tri)) for gia_tri in cac_gradient)))


def kep_chuan_hoa_dao_ham(cac_tham_so: Sequence[ThamSo], chuan_hoa_toi_da: float) -> float:
    """Clip gradients by global L2 norm and return the pre-clip norm."""

    gia_tri_toi_da = float(chuan_hoa_toi_da)
    if gia_tri_toi_da <= 0.0:
        raise LoiBoToiUu("max_norm phai lon hon 0")
    cac_gradient = _cac_gradient_hop_le(cac_tham_so)
    chuan_hoa = float(np.sqrt(sum(float(np.sum(gia_tri * gia_tri)) for gia_tri in cac_gradient)))
    if chuan_hoa > gia_tri_toi_da:
        ti_le = gia_tri_toi_da / chuan_hoa
        for tham_so_don, gradient in zip(cac_tham_so, cac_gradient):
            tham_so_don.grad[...] = (gradient * ti_le).astype(np.float32)
    return chuan_hoa
