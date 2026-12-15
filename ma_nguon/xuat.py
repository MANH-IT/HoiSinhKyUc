from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def tai_ho_so_icc(ho_so):
    if ho_so is None:
        return None
    if isinstance(ho_so, (bytes, bytearray)):
        return bytes(ho_so)
    van_ban = str(ho_so).strip()
    if not van_ban or van_ban.lower() in ("none", "off", "false"):
        return None
    if van_ban.lower() in ("srgb", "srgb-iec61966-2.1", "srgb (default)"):
        from PIL import ImageCms

        da_tao = ImageCms.createProfile("sRGB")
        return ImageCms.ImageCmsProfile(da_tao).tobytes()

    duong_dan = Path(van_ban)
    if not duong_dan.exists():
        raise FileNotFoundError(f"Khong tim thay ICC profile: {duong_dan}")
    return duong_dan.read_bytes()


def _sang_rgb(anh):
    anh = np.asarray(anh)
    if anh.dtype != np.uint8:
        anh = np.clip(anh, 0, 255).astype(np.uint8)
    if anh.ndim == 2:
        return cv2.cvtColor(anh, cv2.COLOR_GRAY2RGB)
    if anh.shape[2] == 4:
        return cv2.cvtColor(anh, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)


def luu_in_an(duong_dan, anh, dpi=300, chat_luong=95, ho_so_icc=None):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duoi = duong_dan.suffix.lower()

    if dpi is not None and dpi <= 0:
        dpi = None

    luu_cac_tuy_chon = {}
    if dpi:
        luu_cac_tuy_chon["dpi"] = (int(dpi), int(dpi))

    if duoi in (".tif", ".tiff"):
        luu_cac_tuy_chon["compression"] = "tiff_lzw"
    elif duoi == ".png":
        luu_cac_tuy_chon["optimize"] = True
    elif duoi in (".jpg", ".jpeg"):
        luu_cac_tuy_chon["quality"] = int(np.clip(chat_luong, 1, 100))
        luu_cac_tuy_chon["subsampling"] = 0
    else:
        raise ValueError(
            f"Dinh dang in an khong ho tro: {duoi} "
            "(chon .png, .tif hoac .jpg)"
        )

    byte_ho_so = tai_ho_so_icc(ho_so_icc)
    if byte_ho_so:
        luu_cac_tuy_chon["icc_profile"] = byte_ho_so

    anh_pil = Image.fromarray(_sang_rgb(anh))
    anh_pil.save(str(duong_dan), **luu_cac_tuy_chon)
    return duong_dan


def in_an_kich_thuoc(duong_dan, dpi=300):
    with Image.open(str(duong_dan)) as anh_pil:
        chieu_rong, chieu_cao = anh_pil.size
    if not dpi:
        raise ValueError("DPI phai lon hon 0")
    return (chieu_rong / dpi, chieu_cao / dpi)
