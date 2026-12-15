"""Reconstruction losses built on the existing Phase 3 autograd Tensor."""

from typing import Any, Tuple

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.loi import Tensor


def chuan_hoa_mat_na(mat_na: Any, hinh_dang_ky_vong: Tuple[int, ...]) -> np.ndarray:
    """Return a float32 [0, 1] mask shaped (B, 1, H, W).

    Phase 2 stores damage masks as uint8 0/255, where 255 means damaged.
    Integer masks are divided by 255; floating masks already in [0, 1] are
    kept as-is. Missing masks are handled by the data loader, not here.
    """

    du_lieu = mat_na.data if isinstance(mat_na, Tensor) else np.asarray(mat_na)
    if not np.issubdtype(du_lieu.dtype, np.number) and du_lieu.dtype != np.bool_:
        raise TypeError("mask phai la mang so")
    if du_lieu.ndim == 2:
        du_lieu = du_lieu[None, None, :, :]
    elif du_lieu.ndim == 3:
        du_lieu = du_lieu[:, None, :, :] if du_lieu.shape[0] == hinh_dang_ky_vong[0] else du_lieu[None, :, :, :]
    elif du_lieu.ndim != 4:
        raise ValueError("mask phai co dang HW, BHW, B1HW hoac BCHW")
    if du_lieu.shape[0] != hinh_dang_ky_vong[0] or du_lieu.shape[2:] != tuple(hinh_dang_ky_vong[2:]):
        raise ValueError("mask khong khop shape cua prediction")
    if du_lieu.shape[1] != 1:
        raise ValueError("mask phai co dung 1 kenh")
    if du_lieu.dtype == np.bool_:
        ket_qua = du_lieu.astype(np.float32)
    elif np.issubdtype(du_lieu.dtype, np.integer):
        if du_lieu.min() < 0 or du_lieu.max() > 255:
            raise ValueError("mask nguyen phai nam trong [0, 255]")
        ket_qua = du_lieu.astype(np.float32) / 255.0
    else:
        cac_gia_tri = du_lieu.astype(np.float32)
        if not np.isfinite(cac_gia_tri).all():
            raise ValueError("mask chua NaN hoac Inf")
        ket_qua = cac_gia_tri / 255.0 if cac_gia_tri.max() > 1.0 else cac_gia_tri
        if ket_qua.min() < 0.0 or ket_qua.max() > 1.0:
            raise ValueError("mask phai nam trong [0, 1] sau chuan hoa")
    return np.ascontiguousarray(ket_qua, dtype=np.float32)


def _du_doan_va_muc_tieu(ket_qua_du_doan: Any, muc_tieu: Any):
    if not isinstance(ket_qua_du_doan, Tensor):
        raise TypeError("prediction phai la Tensor")
    cac_gia_tri = muc_tieu.data if isinstance(muc_tieu, Tensor) else np.asarray(muc_tieu, dtype=np.float32)
    if ket_qua_du_doan.data.ndim != 4:
        raise ValueError("prediction phai co dang NCHW")
    if cac_gia_tri.shape != ket_qua_du_doan.shape:
        raise ValueError("target khong khop shape cua prediction")
    if not np.isfinite(ket_qua_du_doan.data).all() or not np.isfinite(cac_gia_tri).all():
        raise ValueError("prediction hoac target chua NaN/Inf")
    return ket_qua_du_doan, np.asarray(cac_gia_tri, dtype=np.float32)


def _nut_vo_huong(ket_qua_du_doan: Tensor, gia_tri: float, gradient: np.ndarray) -> Tensor:
    ket_qua = Tensor(
        np.array(float(gia_tri), dtype=np.float32),
        dao_ham_yeu_cau=ket_qua_du_doan.requires_grad,
        cac_cha=(ket_qua_du_doan,),
        ham_lan_truyen_nguoc=lambda dao_ham: (
            np.asarray(gradient, dtype=np.float32) * float(np.asarray(dao_ham).reshape(-1)[0]),
        ),
    )
    return ket_qua


def _hieu_co_so(ket_qua_du_doan: Tensor, muc_tieu: np.ndarray, trong_so_l1: float, trong_so_mse: float):
    hieu = ket_qua_du_doan.data - muc_tieu
    gia_tri = trong_so_l1 * np.abs(hieu) + trong_so_mse * hieu * hieu
    vi_phan = trong_so_l1 * np.sign(hieu) + 2.0 * trong_so_mse * hieu
    return hieu, gia_tri, vi_phan


def mat_mat_l1(ket_qua_du_doan: Any, muc_tieu: Any) -> Tensor:
    """Mean absolute error between prediction and target."""

    ket_qua_du_doan, muc_tieu = _du_doan_va_muc_tieu(ket_qua_du_doan, muc_tieu)
    hieu = ket_qua_du_doan.data - muc_tieu
    so_luong = int(hieu.size)
    gradient = np.sign(hieu) / so_luong
    return _nut_vo_huong(ket_qua_du_doan, float(np.mean(np.abs(hieu))), gradient)


def mat_mat_mse(ket_qua_du_doan: Any, muc_tieu: Any) -> Tensor:
    """Mean squared error between prediction and target."""

    ket_qua_du_doan, muc_tieu = _du_doan_va_muc_tieu(ket_qua_du_doan, muc_tieu)
    hieu = ket_qua_du_doan.data - muc_tieu
    so_luong = int(hieu.size)
    gradient = 2.0 * hieu / so_luong
    return _nut_vo_huong(ket_qua_du_doan, float(np.mean(hieu * hieu)), gradient)


def mat_mat_tai_tao(
    ket_qua_du_doan: Any,
    muc_tieu: Any,
    *,
    trong_so_l1: float = 1.0,
    trong_so_mse: float = 0.0,
) -> Tensor:
    """Weighted combination ``lambda1 * L1 + lambda2 * MSE``."""

    ket_qua_du_doan, muc_tieu = _du_doan_va_muc_tieu(ket_qua_du_doan, muc_tieu)
    l1 = float(trong_so_l1)
    mse = float(trong_so_mse)
    if l1 < 0.0 or mse < 0.0 or l1 + mse <= 0.0:
        raise ValueError("tổng l1_weight va mse_weight phai lon hon 0")
    _, gia_tri, vi_phan = _hieu_co_so(ket_qua_du_doan, muc_tieu, l1, mse)
    so_luong = int(gia_tri.size)
    return _nut_vo_huong(ket_qua_du_doan, float(np.mean(gia_tri)), vi_phan / so_luong)


def mat_mat_tai_tao_nhan_biet_mat_na(
    ket_qua_du_doan: Any,
    muc_tieu: Any,
    mat_na: Any,
    *,
    trong_so_l1: float = 1.0,
    trong_so_mse: float = 0.0,
    trong_so_co_mat_na: float = 1.0,
    trong_so_khong_mat_na: float = 0.0,
    nguong_hu_hai: float = 0.5,
) -> Tensor:
    """Mask-aware loss ``alpha * L_masked + beta * L_unmasked``.

    Damaged pixels are those with normalised mask >= damage_threshold. If a
    region is empty (mask all 0 or all 1), that term falls back to the full
    image mean so training never degenerates to a constant zero loss.
    """

    ket_qua_du_doan, muc_tieu = _du_doan_va_muc_tieu(ket_qua_du_doan, muc_tieu)
    l1 = float(trong_so_l1)
    mse = float(trong_so_mse)
    alpha = float(trong_so_co_mat_na)
    beta = float(trong_so_khong_mat_na)
    nguong = float(nguong_hu_hai)
    if l1 < 0.0 or mse < 0.0 or l1 + mse <= 0.0:
        raise ValueError("tổng l1_weight va mse_weight phai lon hon 0")
    if alpha < 0.0 or beta < 0.0 or alpha + beta <= 0.0:
        raise ValueError("tổng masked_weight va unmasked_weight phai lon hon 0")
    if not 0.0 < nguong <= 1.0:
        raise ValueError("damage_threshold phai nam trong (0, 1]")
    cac_gia_tri_mat_na = np.broadcast_to(chuan_hoa_mat_na(mat_na, ket_qua_du_doan.shape), ket_qua_du_doan.shape)
    _, gia_tri, vi_phan = _hieu_co_so(ket_qua_du_doan, muc_tieu, l1, mse)

    bi_hong = cac_gia_tri_mat_na >= nguong
    lua_chon = (bi_hong, ~bi_hong)
    cac_trong_so = (alpha, beta)
    tong = 0.0
    gradient = np.zeros_like(gia_tri, dtype=np.float32)
    cac_so_luong = []
    for bo_chon, trong_so in zip(lua_chon, cac_trong_so):
        so_luong = int(np.count_nonzero(bo_chon))
        cac_so_luong.append(so_luong)
        if trong_so == 0.0:
            continue
        if so_luong == 0:
            da_chon = np.ones_like(gia_tri, dtype=bool)
            so_luong = int(gia_tri.size)
        else:
            da_chon = bo_chon
        gia_tri_da_chon = float(np.mean(gia_tri[da_chon]))
        tong += trong_so * gia_tri_da_chon
        gradient[da_chon] += (trong_so / so_luong) * vi_phan[da_chon]

    ket_qua = _nut_vo_huong(ket_qua_du_doan, tong, gradient)
    ket_qua.mask_fallback = {
        "masked_empty": cac_so_luong[0] == 0 and alpha > 0.0,
        "unmasked_empty": cac_so_luong[1] == 0 and beta > 0.0,
    }
    ket_qua.masked_count = cac_so_luong[0]
    ket_qua.unmasked_count = cac_so_luong[1]
    return ket_qua
