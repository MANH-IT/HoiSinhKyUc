import json
from pathlib import Path

import cv2
import numpy as np


def _nhu_bgr(anh):
    anh = np.asarray(anh)
    if anh.ndim == 2:
        return cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR)
    if anh.ndim == 3 and anh.shape[2] == 4:
        return cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    return anh


def _chuan_hoa_mat_na(mat_na, hinh_dang):
    if mat_na is None:
        return np.ones(hinh_dang[:2], dtype=np.uint8) * 255

    if isinstance(mat_na, (str, Path)):
        from ma_nguon.tien_ich_io import tai_anh

        mat_na = tai_anh(str(mat_na), thang_xam=True)

    mat_na = np.asarray(mat_na)
    if mat_na.ndim == 3:
        mat_na = cv2.cvtColor(mat_na, cv2.COLOR_BGR2GRAY)
    if mat_na.shape[:2] != hinh_dang[:2]:
        mat_na = cv2.resize(
            mat_na,
            (hinh_dang[1], hinh_dang[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return (mat_na > 0).astype(np.uint8) * 255


def dieu_chinh_hsv_vung(
    anh,
    mat_na,
    dich_chuyen_sac_thai=0.0,
    do_bao_hoa=1.0,
    gia_tri=1.0,
):
    bgr = _nhu_bgr(anh)
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    nhi_phan = _chuan_hoa_mat_na(mat_na, bgr.shape)
    if not np.any(nhi_phan):
        return bgr.copy()

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    sac_thai = hsv[:, :, 0].astype(np.int16)
    bao_hoa = hsv[:, :, 1].astype(np.float32)
    kiem_dinh = hsv[:, :, 2].astype(np.float32)

    sac_thai = (sac_thai + int(round(dich_chuyen_sac_thai))) % 180
    bao_hoa = np.clip(bao_hoa * float(do_bao_hoa), 0, 255)
    kiem_dinh = np.clip(kiem_dinh * float(gia_tri), 0, 255)

    vung = nhi_phan > 0
    ket_qua_hsv = hsv.copy()
    ket_qua_hsv[:, :, 0] = np.where(vung, sac_thai, hsv[:, :, 0])
    ket_qua_hsv[:, :, 1] = np.where(vung, bao_hoa, hsv[:, :, 1])
    ket_qua_hsv[:, :, 2] = np.where(vung, kiem_dinh, hsv[:, :, 2])

    ket_qua_hsv = np.clip(ket_qua_hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ket_qua_hsv, cv2.COLOR_HSV2BGR)


def to_lai_vung(
    anh,
    mat_na,
    hsv_muc_tieu,
    cuong_do=0.5,
):
    bgr = _nhu_bgr(anh)
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)

    nhi_phan = _chuan_hoa_mat_na(mat_na, bgr.shape)
    if not np.any(nhi_phan):
        return bgr.copy()

    cuong_do = float(np.clip(cuong_do, 0.0, 1.0))
    muc_tieu = np.asarray(hsv_muc_tieu, dtype=np.float32).reshape(3)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    vung = nhi_phan > 0

    # Circular hue blend.
    chenh_lech_sac_thai = muc_tieu[0] - hsv[:, :, 0]
    chenh_lech_sac_thai = ((chenh_lech_sac_thai + 90) % 180) - 90
    sac_thai_moi = hsv[:, :, 0] + chenh_lech_sac_thai * cuong_do
    sac_thai_moi = sac_thai_moi % 180

    bao_hoa_moi = hsv[:, :, 1] + (muc_tieu[1] - hsv[:, :, 1]) * cuong_do
    bao_hoa_moi = np.clip(bao_hoa_moi, 0, 255)

    # Keep luminance (V) mostly intact to preserve texture.
    kiem_dinh_moi = hsv[:, :, 2]

    hsv[:, :, 0] = np.where(vung, sac_thai_moi, hsv[:, :, 0])
    hsv[:, :, 1] = np.where(vung, bao_hoa_moi, hsv[:, :, 1])
    hsv[:, :, 2] = np.where(vung, kiem_dinh_moi, hsv[:, :, 2])

    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def ap_dung_cac_quy_tac_mau(anh, cac_quy_tac):
    ket_qua = _nhu_bgr(anh).copy()
    if not cac_quy_tac:
        return ket_qua

    for quy_tac in cac_quy_tac:
        quy_tac = dict(quy_tac)
        mat_na = quy_tac.get("mask", None)
        if "target_color" in quy_tac or "target_hsv" in quy_tac:
            muc_tieu = quy_tac.get("target_color", quy_tac.get("target_hsv"))
            ket_qua = to_lai_vung(
                ket_qua,
                mat_na,
                muc_tieu,
                cuong_do=quy_tac.get("strength", 0.5),
            )
        else:
            ket_qua = dieu_chinh_hsv_vung(
                ket_qua,
                mat_na,
                dich_chuyen_sac_thai=quy_tac.get("hue_shift", 0.0),
                do_bao_hoa=quy_tac.get("saturation", 1.0),
                gia_tri=quy_tac.get("value", 1.0),
            )
    return ket_qua


def tai_cac_quy_tac(duong_dan):
    duong_dan = Path(duong_dan)
    if not duong_dan.exists():
        raise FileNotFoundError(f"Khong tim thay file quy tac mau: {duong_dan}")
    with duong_dan.open("r", encoding="utf-8") as xu_ly:
        du_lieu = json.load(xu_ly)
    if isinstance(du_lieu, dict):
        du_lieu = du_lieu.get("rules", [])
    if not isinstance(du_lieu, list):
        raise ValueError("File quy tac mau phai la danh sach hoac object co khoa 'rules'")
    return du_lieu


# Preset color references for common Vietnamese military uniforms
# (OpenCV HSV scale: H 0-179, S 0-255, V 0-255).
CAC_MAU_DAT_SAN = {
    "olive_uniform": {
        "label": "Lục quân (xanh olive)",
        "description": "Áo lính bộ binh màu xanh olive, phổ biến nhất.",
        "target_color": [45, 90, 80],
        "strength": 0.6,
    },
    "jungle_green": {
        "label": "Rằn ri / rừng núi",
        "description": "Xanh rêu đậm cho quân phục dã chiến rừng núi.",
        "target_color": [60, 130, 60],
        "strength": 0.6,
    },
    "khaki_uniform": {
        "label": "Kaki vàng",
        "description": "Quân phục kaki thời kháng chiến chống Pháp.",
        "target_color": [25, 60, 140],
        "strength": 0.6,
    },
    "navy_uniform": {
        "label": "Hải quân (xanh đen)",
        "description": "Quân phục hải quân xanh nước biển đậm.",
        "target_color": [110, 120, 60],
        "strength": 0.6,
    },
    "coast_guard_blue": {
        "label": "Cảnh sát biển",
        "description": "Xanh biển sáng hơn, dùng cho lực lượng cảnh sát biển.",
        "target_color": [100, 150, 110],
        "strength": 0.6,
    },
    "air_force_blue": {
        "label": "Không quân (xanh da trời)",
        "description": "Quân phục phòng không - không quân màu xanh da trời.",
        "target_color": [105, 95, 140],
        "strength": 0.55,
    },
    "border_guard_green": {
        "label": "Biên phòng (xanh lá đậm)",
        "description": "Quân phục bộ đội biên phòng xanh lá đậm.",
        "target_color": [55, 120, 70],
        "strength": 0.6,
    },
    "police_green": {
        "label": "Công an (xanh rêu)",
        "description": "Trang phục công an nhân dân màu xanh rêu.",
        "target_color": [40, 110, 75],
        "strength": 0.6,
    },
    "militia_brown": {
        "label": "Dân quân tự vệ (nâu đất)",
        "description": "Áo dân quân tự vệ màu nâu đất.",
        "target_color": [15, 90, 95],
        "strength": 0.6,
    },
    "dark_green": {
        "label": "Xanh rêu đậm",
        "description": "Tông xanh lá tối cho ảnh mờ, thiếu sáng.",
        "target_color": [50, 100, 55],
        "strength": 0.55,
    },
}


def cac_ten_mau_dat_san():
    return list(CAC_MAU_DAT_SAN)


def quy_tac_mau_dat_san(ten_mau_dat_san, mat_na=None, cuong_do=None):
    if ten_mau_dat_san not in CAC_MAU_DAT_SAN:
        raise ValueError(f"Preset khong ho tro: {ten_mau_dat_san}")
    mau_dat_san = CAC_MAU_DAT_SAN[ten_mau_dat_san]
    quy_tac = {
        "name": mau_dat_san["label"],
        "mask": mat_na,
        "target_color": list(mau_dat_san["target_color"]),
        "strength": mau_dat_san["strength"] if cuong_do is None else cuong_do,
    }
    return quy_tac


def ap_dung_mau_dat_san(anh, mat_na, ten_mau_dat_san, cuong_do=None):
    return ap_dung_cac_quy_tac_mau(anh, [quy_tac_mau_dat_san(ten_mau_dat_san, mat_na, cuong_do)])
