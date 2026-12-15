import cv2
import numpy as np

from ma_nguon import dip


_LAPLACE = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


def _nhu_bgr_va_xam(anh):
    anh = np.asarray(anh)
    if anh.ndim == 2:
        return cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR), anh
    if anh.ndim == 3 and anh.shape[2] == 4:
        anh = cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    return anh, xam


def do_ruc_ro(anh):
    bgr, _ = _nhu_bgr_va_xam(anh)
    xanh_lam, xanh_la, do = cv2.split(bgr.astype(np.float32))
    xanh_la_do = do - xanh_la
    xanh_lam_vang = 0.5 * (do + xanh_la) - xanh_lam
    std = np.sqrt(xanh_la_do.std() ** 2 + xanh_lam_vang.std() ** 2)
    trung_binh = np.sqrt(xanh_la_do.mean() ** 2 + xanh_lam_vang.mean() ** 2)
    return float(std + 0.3 * trung_binh)


def do_net(anh):
    _, xam = _nhu_bgr_va_xam(anh)
    return float(dip.tich_chap(xam, _LAPLACE).var())


def do_sang(anh):
    _, xam = _nhu_bgr_va_xam(anh)
    return float(xam.mean())


def tuong_phan(anh):
    _, xam = _nhu_bgr_va_xam(anh)
    return float(xam.std())


def nhieu(anh):
    _, xam = _nhu_bgr_va_xam(anh)
    da_lam_muot = dip.lam_mo_gauss_thuc(xam, kich_thuoc=7, sigma=1.0)
    if xam.dtype == np.uint8:
        da_lam_muot = np.clip(np.rint(da_lam_muot), 0, 255).astype(np.uint8)
    phan_du = xam.astype(np.float32) - da_lam_muot.astype(np.float32)
    return float(np.median(np.abs(phan_du)) * 1.4826)


def kep(anh):
    _, xam = _nhu_bgr_va_xam(anh)
    diem_anh = xam.astype(np.float32) / 255.0
    bong = float(np.mean(diem_anh <= 0.004))
    noi_bat = float(np.mean(diem_anh >= 0.996))
    return {"shadow": bong, "highlight": noi_bat}


def phan_tich(anh):
    anh = np.asarray(anh)
    chieu_cao, chieu_rong = anh.shape[:2]
    _, xam = _nhu_bgr_va_xam(anh)
    return {
        "width": int(chieu_rong),
        "height": int(chieu_cao),
        "brightness": do_sang(xam),
        "contrast": tuong_phan(xam),
        "sharpness": do_net(xam),
        "colorfulness": do_ruc_ro(anh),
        "noise": nhieu(xam),
        "clipping": kep(xam),
    }


CAC_NHAN_TEN = {
    "width": "Width",
    "height": "Height",
    "brightness": "Brightness",
    "contrast": "Contrast",
    "sharpness": "Laplacian sharpness",
    "colorfulness": "Colorfulness",
    "noise": "Noise (MAD)",
}


def bao_cao_dinh_dang(truoc, sau):
    cac_dong = [
        f"{'Metric':<22}{'Before':>14}{'After':>14}",
        "-" * 50,
    ]
    for khoa, nhan_ten in CAC_NHAN_TEN.items():
        cac_dong.append(
            f"{nhan_ten:<22}{truoc[khoa]:>14.2f}{sau[khoa]:>14.2f}"
        )

    truoc_kep = truoc["clipping"]
    sau_kep = sau["clipping"]
    cac_dong.append(
        "Clipping shadow  "
        f"{truoc_kep['shadow'] * 100:>12.2f}%"
        f"{sau_kep['shadow'] * 100:>13.2f}%"
    )
    cac_dong.append(
        "Clipping highlight"
        f"{truoc_kep['highlight'] * 100:>12.2f}%"
        f"{sau_kep['highlight'] * 100:>13.2f}%"
    )
    return "\n".join(cac_dong)
