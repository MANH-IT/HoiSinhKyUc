"""Deterministic, aligned patch sampling for LQ/GT/mask triplets."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np


class LoiBoLayMauManh(ValueError):
    """Raised for invalid patch geometry or misaligned inputs."""


def sang_nchw(anh: Any, *, ten: str = "image") -> np.ndarray:
    """Convert an H×W or H×W×C image into a float32 [0, 1] 1CHW array."""

    du_lieu = np.asarray(anh)
    if du_lieu.ndim == 2:
        du_lieu = du_lieu[:, :, None]
    if du_lieu.ndim != 3 or du_lieu.shape[2] not in (1, 3):
        raise LoiBoLayMauManh(f"{ten} phai co dang HW hoac HWC voi 1/3 kenh")
    if du_lieu.shape[0] <= 0 or du_lieu.shape[1] <= 0:
        raise LoiBoLayMauManh(f"{ten} co kich thuoc khong hop le")
    if du_lieu.dtype == np.bool_:
        ket_qua = du_lieu.astype(np.float32)
    elif np.issubdtype(du_lieu.dtype, np.integer):
        if du_lieu.min() < 0 or du_lieu.max() > 255:
            raise LoiBoLayMauManh(f"{ten} nguyen phai nam trong [0, 255]")
        ket_qua = du_lieu.astype(np.float32) / 255.0
    else:
        cac_gia_tri = du_lieu.astype(np.float32)
        if not np.isfinite(cac_gia_tri).all():
            raise LoiBoLayMauManh(f"{ten} chua NaN hoac Inf")
        ket_qua = cac_gia_tri / 255.0 if cac_gia_tri.max() > 1.0 else cac_gia_tri
        if ket_qua.min() < 0.0 or ket_qua.max() > 1.0:
            raise LoiBoLayMauManh(f"{ten} phai nam trong [0, 1] sau chuan hoa")
    cac_kenh = np.transpose(ket_qua, (2, 0, 1))
    return np.ascontiguousarray(cac_kenh[None, ...], dtype=np.float32)


def gom_cac_manh(cac_manh: Tuple[np.ndarray, ...]) -> np.ndarray:
    """Stack 1CHW patches into an NCHW batch."""

    if not cac_manh:
        raise LoiBoLayMauManh("danh sach patch rong")
    cac_hinh_dang = {tuple(manh.shape) for manh in cac_manh}
    if len(cac_hinh_dang) != 1:
        raise LoiBoLayMauManh("cac patch khong cung shape")
    return np.concatenate(cac_manh, axis=0).astype(np.float32)


@dataclass(frozen=True)
class BoLayMauManh:
    """Sample equal coordinates from all three inputs of one pair."""

    kich_thuoc_manh: int

    def __post_init__(self) -> None:
        if int(self.kich_thuoc_manh) <= 0:
            raise LoiBoLayMauManh("patch_size phai lon hon 0")

    def toa_do(
        self,
        chieu_cao: int,
        chieu_rong: int,
        bo_sinh_ngau_nhien: Optional[np.random.Generator] = None,
        *,
        co_dinh: bool = False,
    ) -> Tuple[int, int]:
        """Return (top, left); fixed mode always returns the centre crop."""

        kich_thuoc = int(self.kich_thuoc_manh)
        if kich_thuoc > chieu_cao or kich_thuoc > chieu_rong:
            raise LoiBoLayMauManh("patch_size lon hon kich thuoc anh")
        if co_dinh:
            return (chieu_cao - kich_thuoc) // 2, (chieu_rong - kich_thuoc) // 2
        if bo_sinh_ngau_nhien is None:
            raise LoiBoLayMauManh("can rng khi fixed=False")
        tren = int(bo_sinh_ngau_nhien.integers(0, chieu_cao - kich_thuoc + 1))
        trai = int(bo_sinh_ngau_nhien.integers(0, chieu_rong - kich_thuoc + 1))
        return tren, trai

    def sample(
        self,
        chat_luong_thap: np.ndarray,
        chuan: np.ndarray,
        mat_na: Optional[np.ndarray],
        bo_sinh_ngau_nhien: Optional[np.random.Generator] = None,
        *,
        co_dinh: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Crop LQ, GT and mask at identical coordinates and return NCHW arrays."""

        mang_chat_luong_thap = np.asarray(chat_luong_thap)
        mang_chuan = np.asarray(chuan)
        if mang_chat_luong_thap.shape[:2] != mang_chuan.shape[:2]:
            raise LoiBoLayMauManh("LQ va GT khong khop kich thuoc khong gian")
        chieu_cao, chieu_rong = mang_chat_luong_thap.shape[:2]
        tren, trai = self.toa_do(chieu_cao, chieu_rong, bo_sinh_ngau_nhien, co_dinh=co_dinh)
        kich_thuoc = int(self.kich_thuoc_manh)
        manh_chat_luong_thap = sang_nchw(mang_chat_luong_thap[tren : tren + kich_thuoc, trai : trai + kich_thuoc, :], ten="lq")
        manh_chuan = sang_nchw(mang_chuan[tren : tren + kich_thuoc, trai : trai + kich_thuoc, :], ten="gt")
        if mat_na is None:
            manh_mat_na = np.zeros((1, 1, kich_thuoc, kich_thuoc), dtype=np.float32)
        else:
            mang_mat_na = np.asarray(mat_na)
            if mang_mat_na.ndim == 3 and mang_mat_na.shape[2] == 1:
                mang_mat_na = mang_mat_na[:, :, 0]
            if mang_mat_na.ndim != 2 or mang_mat_na.shape != (chieu_cao, chieu_rong):
                raise LoiBoLayMauManh("mask phai co dang HW va khop anh")
            manh_mat_na = sang_nchw(mang_mat_na[tren : tren + kich_thuoc, trai : trai + kich_thuoc], ten="mask")
            if manh_mat_na.max() > 1.0:
                manh_mat_na = manh_mat_na / 255.0
        return manh_chat_luong_thap, manh_chuan, manh_mat_na
