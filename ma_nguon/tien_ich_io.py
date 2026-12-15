from pathlib import Path

import cv2
import numpy as np


def tai_anh(duong_dan, thang_xam=False):
    duong_dan = Path(duong_dan)
    if not duong_dan.exists():
        raise FileNotFoundError(f"Khong tim thay anh: {duong_dan}")

    du_lieu = np.fromfile(str(duong_dan), dtype=np.uint8)
    if du_lieu.size == 0:
        raise ValueError(f"File anh rong hoac khong doc duoc: {duong_dan}")

    co = cv2.IMREAD_GRAYSCALE if thang_xam else cv2.IMREAD_COLOR
    anh = cv2.imdecode(du_lieu, co)
    if anh is None:
        raise ValueError(f"Khong giai ma duoc anh: {duong_dan}")
    return anh


def luu_anh(duong_dan, anh):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)

    duoi = duong_dan.suffix.lower() or ".png"
    thanh_cong, da_ma_hoa = cv2.imencode(duoi, anh)
    if not thanh_cong:
        raise ValueError(f"Khong ghi duoc dinh dang {duoi}: {duong_dan}")

    da_ma_hoa.tofile(str(duong_dan))
    return duong_dan


def sang_bgr(anh):
    if anh.ndim == 2:
        return cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR)
    if anh.shape[2] == 4:
        return cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    return anh


def sang_rgb(anh):
    return cv2.cvtColor(sang_bgr(anh), cv2.COLOR_BGR2RGB)
