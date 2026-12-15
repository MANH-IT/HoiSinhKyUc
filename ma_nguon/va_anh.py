import cv2
import numpy as np

from ma_nguon import dip
from ma_nguon.va_anh_thu_cong import va_anh_khuech_tan, va_anh_mau_ghep, va_anh_fmm


def _sang_xam(anh):
    mang = np.asarray(anh)
    if mang.ndim == 2:
        return mang
    if mang.ndim == 3 and mang.shape[2] == 4:
        mang = cv2.cvtColor(mang, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(mang, cv2.COLOR_BGR2GRAY)


def _sang_xam_thu_cong(anh):
    mang = np.asarray(anh)
    if mang.ndim == 2:
        return mang.astype(np.float64)
    if mang.ndim == 3 and mang.shape[2] == 4:
        mang = mang[:, :, :3]
    if mang.ndim != 3:
        raise ValueError("Anh phai la ma tran 2D hoac 3D")
    return (
        mang[:, :, 0].astype(np.float64) * 0.114
        + mang[:, :, 1].astype(np.float64) * 0.587
        + mang[:, :, 2].astype(np.float64) * 0.299
    )


def _kep_uint8(mang):
    return np.clip(np.rint(mang), 0, 255).astype(np.uint8)


def _nhan_le(kich_thuoc, toi_thieu=3):
    return max(toi_thieu, int(kich_thuoc) | 1)


def _cac_thanh_phan_thu_cong(mat_na):
    chieu_cao, chieu_rong = mat_na.shape
    cac_nhan_ten = np.zeros((chieu_cao, chieu_rong), dtype=np.int32)
    cac_nhom = []
    cac_lan_can = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    for y_bat_dau, x_bat_dau in np.argwhere(mat_na > 0):
        y_bat_dau, x_bat_dau = int(y_bat_dau), int(x_bat_dau)
        if cac_nhan_ten[y_bat_dau, x_bat_dau]:
            continue
        nhan_ten = len(cac_nhom) + 1
        chong = [(y_bat_dau, x_bat_dau)]
        cac_diem = []
        cac_nhan_ten[y_bat_dau, x_bat_dau] = nhan_ten
        while chong:
            cy, cx = chong.pop()
            cac_diem.append((cy, cx))
            for dy, dx in cac_lan_can:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < chieu_cao and 0 <= nx < chieu_rong and mat_na[ny, nx] > 0 and not cac_nhan_ten[ny, nx]:
                    cac_nhan_ten[ny, nx] = nhan_ten
                    chong.append((ny, nx))
        cac_nhom.append(np.asarray(cac_diem, dtype=np.int32))
    return cac_nhan_ten, cac_nhom


def _dien_tich_bao_loi(cac_diem):
    if len(cac_diem) < 3:
        return 0.0
    co_thu_tu = sorted((int(x), int(y)) for y, x in cac_diem)

    def cheo(goc, a, b):
        return (a[0] - goc[0]) * (b[1] - goc[1]) - (a[1] - goc[1]) * (b[0] - goc[0])

    duoi = []
    for diem in co_thu_tu:
        while len(duoi) >= 2 and cheo(duoi[-2], duoi[-1], diem) <= 0:
            duoi.pop()
        duoi.append(diem)
    tren = []
    for diem in reversed(co_thu_tu):
        while len(tren) >= 2 and cheo(tren[-2], tren[-1], diem) <= 0:
            tren.pop()
        tren.append(diem)
    bao = duoi[:-1] + tren[:-1]
    dien_tich = 0.0
    for chi_so, (x1, y1) in enumerate(bao):
        x2, y2 = bao[(chi_so + 1) % len(bao)]
        dien_tich += x1 * y2 - x2 * y1
    return abs(dien_tich) * 0.5


def _dac_trung_thanh_phan_thu_cong(cac_diem, xam, trung_binh_cuc_bo, nhan_ten):
    dien_tich = int(len(cac_diem))
    ys = cac_diem[:, 0]
    xs = cac_diem[:, 1]
    x, y = int(xs.min()), int(ys.min())
    chieu_rong_hop = int(xs.max() - x + 1)
    chieu_cao_hop = int(ys.max() - y + 1)
    dien_tich_bao = _dien_tich_bao_loi(cac_diem)
    do_dac_loi = float(dien_tich / dien_tich_bao) if dien_tich_bao > 0 else 1.0
    ti_le_ti_le_khung = float(max(chieu_rong_hop, chieu_cao_hop) / max(1, min(chieu_rong_hop, chieu_cao_hop)))
    do_dac = float(dien_tich / max(1, chieu_rong_hop * chieu_cao_hop))
    tuong_phan_cuc_bo = float(np.mean(np.abs(trung_binh_cuc_bo[ys, xs] - xam[ys, xs])))
    diem_anh_tong = int(xam.size)

    if ti_le_ti_le_khung >= 4.0:
        loai = "scratch"
    elif dien_tich < 64 and do_dac >= 0.45:
        loai = "dust"
    elif dien_tich >= max(256, int(0.01 * diem_anh_tong)):
        loai = "peeling"
    else:
        loai = "defect"

    return {
        "id": int(nhan_ten),
        "area": dien_tich,
        "bbox": [x, y, chieu_rong_hop, chieu_cao_hop],
        "centroid": [float(xs.mean()), float(ys.mean())],
        "aspect_ratio": ti_le_ti_le_khung,
        "extent": do_dac,
        "solidity": do_dac_loi,
        "local_contrast": tuong_phan_cuc_bo,
        "kind": loai,
        "confidence": float(min(1.0, tuong_phan_cuc_bo / 64.0)),
    }


def _lam_mo_thu_cong(xam, sigma):
    kich_thuoc = max(3, int(np.ceil(sigma * 6.0)) | 1)
    return dip.lam_mo_gauss_thuc(xam, kich_thuoc=kich_thuoc, sigma=sigma)


def mat_na_gian_no(mat_na, so_vong=1, kich_thuoc_nhan=3):
    nhan = np.ones((kich_thuoc_nhan, kich_thuoc_nhan), dtype=np.uint8)
    return cv2.dilate(mat_na, nhan, iterations=max(0, int(so_vong)))


def mat_na_an_mon(mat_na, so_vong=1, kich_thuoc_nhan=3):
    nhan = np.ones((kich_thuoc_nhan, kich_thuoc_nhan), dtype=np.uint8)
    return cv2.erode(mat_na, nhan, iterations=max(0, int(so_vong)))


def chuan_hoa_mat_na(mat_na, hinh_dang_anh=None):
    if mat_na is None:
        raise ValueError("Mask khong duoc la None")

    mang = np.asarray(mat_na)
    if mang.ndim == 3:
        mang = cv2.cvtColor(mang, cv2.COLOR_BGR2GRAY) if mang.shape[2] in (3, 4) else mang[:, :, 0]

    if hinh_dang_anh is not None and mang.shape[:2] != tuple(hinh_dang_anh[:2]):
        raise ValueError(
            "Mask phai cung kich thuoc voi anh: "
            f"{mang.shape[:2]} != {tuple(hinh_dang_anh[:2])}"
        )

    if mang.dtype != np.uint8:
        mang = _kep_uint8(mang)
    return np.where(mang > 0, 255, 0).astype(np.uint8)


def la_mat_na_rong(mat_na):
    if mat_na is None:
        return True
    mang = np.asarray(mat_na)
    if mang.size == 0:
        return True
    return not bool(np.any(mang > 0))


def thong_ke_mat_na(mat_na):
    mang = np.asarray(mat_na)
    if mang.ndim == 3:
        mang = mang[:, :, 0]
    tong = int(mang.size) if mang.size else 0
    diem_anh_khuyet_diem = int(np.count_nonzero(mang > 0))
    return {
        "total_pixels": tong,
        "defect_pixels": diem_anh_khuyet_diem,
        "defect_ratio": float(diem_anh_khuyet_diem / tong) if tong else 0.0,
        "is_empty": diem_anh_khuyet_diem == 0,
    }


def va_anh(
    anh,
    mat_na,
    ban_kinh=3,
    phuong_phap="telea",
    *,
    kich_thuoc_manh=9,
    ban_kinh_tim_kiem=15,
    so_vong=300,
):
    mang_mat_na = np.asarray(mat_na)
    if mang_mat_na.ndim == 3:
        mang_mat_na = cv2.cvtColor(mang_mat_na, cv2.COLOR_BGR2GRAY)

    if mang_mat_na.shape[:2] != np.asarray(anh).shape[:2]:
        raise ValueError("Mask phai cung kich thuoc voi anh")

    mat_na_nhi_phan = np.where(mang_mat_na > 0, 255, 0).astype(np.uint8)
    if not np.any(mat_na_nhi_phan):
        return np.asarray(anh).copy()

    if phuong_phap in ("telea", "ns"):
        co = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}
        return cv2.inpaint(anh, mat_na_nhi_phan, float(ban_kinh), co[phuong_phap])
    if phuong_phap == "fmm_manual":
        return va_anh_fmm(anh, mat_na_nhi_phan, ban_kinh=ban_kinh)
    if phuong_phap == "exemplar":
        return va_anh_mau_ghep(
            anh,
            mat_na_nhi_phan,
            kich_thuoc_manh=kich_thuoc_manh,
            ban_kinh_tim_kiem=ban_kinh_tim_kiem,
        )
    if phuong_phap == "diffusion":
        return va_anh_khuech_tan(anh, mat_na_nhi_phan, so_vong=so_vong)
    raise ValueError(f"Phuong phap inpaint khong ho tro: {phuong_phap}")


def _kiem_tra_cach_cai_dat(cach_cai_dat):
    if cach_cai_dat not in ("opencv", "manual"):
        raise ValueError(f"Implementation khong ho tro: {cach_cai_dat}")


def mat_na_tu_cac_khuyet_diem_toi(anh, nguong=35, gian_no=1, thich_nghi=False, cach_cai_dat="opencv"):
    _kiem_tra_cach_cai_dat(cach_cai_dat)
    if cach_cai_dat == "manual":
        xam = _sang_xam_thu_cong(anh)
        if thich_nghi:
            cuc_bo = _lam_mo_thu_cong(xam, max(3.0, xam.shape[1] / 20.0))
            mat_na = (xam < nguong) | (
                (cuc_bo - xam) >= max(8.0, float(nguong) * 0.5)
            )
        else:
            mat_na = xam < nguong
        ket_qua = np.where(mat_na, 255, 0).astype(np.uint8)
        if gian_no and gian_no > 0:
            ket_qua = dip.phep_gian_no(ket_qua, kich_thuoc_nhan=3, so_vong=int(gian_no))
        return ket_qua

    xam = _sang_xam(anh)
    if thich_nghi:
        cuc_bo = cv2.GaussianBlur(xam, (0, 0), sigmaX=max(3.0, xam.shape[1] / 20.0))
        mat_na = (xam < nguong) | (
            (cuc_bo.astype(np.float32) - xam.astype(np.float32)) >= max(8.0, float(nguong) * 0.5)
        )
    else:
        mat_na = xam < nguong
    mat_na = np.where(mat_na, 255, 0).astype(np.uint8)
    if gian_no and gian_no > 0:
        mat_na = mat_na_gian_no(mat_na, so_vong=gian_no)
    return mat_na


def mat_na_tu_cac_khuyet_diem_sang(anh, nguong=240, gian_no=1, thich_nghi=False, cach_cai_dat="opencv"):
    _kiem_tra_cach_cai_dat(cach_cai_dat)
    if cach_cai_dat == "manual":
        xam = _sang_xam_thu_cong(anh)
        if thich_nghi:
            cuc_bo = _lam_mo_thu_cong(xam, max(3.0, xam.shape[1] / 20.0))
            noi_bat = dip.mu_tren(_kep_uint8(xam), nhan=5)
            mat_na = (xam > nguong) | (
                (xam - cuc_bo) >= max(8.0, (255.0 - float(nguong)) * 0.5)
            ) | (noi_bat >= max(8.0, (255.0 - float(nguong)) * 0.5))
        else:
            mat_na = xam > nguong
        ket_qua = np.where(mat_na, 255, 0).astype(np.uint8)
        if gian_no and gian_no > 0:
            ket_qua = dip.phep_gian_no(ket_qua, kich_thuoc_nhan=3, so_vong=int(gian_no))
        return ket_qua

    xam = _sang_xam(anh)
    if thich_nghi:
        cuc_bo = cv2.GaussianBlur(xam, (0, 0), sigmaX=max(3.0, xam.shape[1] / 20.0))
        mat_na = (xam > nguong) | (
            (xam.astype(np.float32) - cuc_bo.astype(np.float32)) >= max(8.0, (255.0 - float(nguong)) * 0.5)
        )
    else:
        mat_na = xam > nguong
    mat_na = np.where(mat_na, 255, 0).astype(np.uint8)
    if gian_no and gian_no > 0:
        mat_na = mat_na_gian_no(mat_na, so_vong=gian_no)
    return mat_na


def phat_hien_cac_vet_xuoc(anh, kich_thuoc_nhan=9, nguong=12, do_nhay=1.0, cach_cai_dat="opencv"):
    _kiem_tra_cach_cai_dat(cach_cai_dat)
    if cach_cai_dat == "manual":
        xam = _kep_uint8(_sang_xam_thu_cong(anh))
        mu_den = dip.mu_den(xam, nhan=_nhan_le(kich_thuoc_nhan))
        gia_tri = max(4, int(float(nguong) * float(do_nhay)))
        return np.where(mu_den >= gia_tri, 255, 0).astype(np.uint8)

    xam = _sang_xam(anh)
    kich_thuoc_nhan = max(3, int(kich_thuoc_nhan) | 1)
    nhan = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kich_thuoc_nhan, kich_thuoc_nhan),
    )
    mu_den = cv2.morphologyEx(xam, cv2.MORPH_BLACKHAT, nhan)
    gia_tri = max(4, int(float(nguong) * float(do_nhay)))
    _, mat_na = cv2.threshold(
        mu_den,
        gia_tri,
        255,
        cv2.THRESH_BINARY,
    )
    return mat_na.astype(np.uint8)


def _dac_trung_thanh_phan(mat_na, xam, trung_binh_cuc_bo):
    so_luong, cac_nhan_ten, thong_ke, trong_tam = cv2.connectedComponentsWithStats(
        mat_na,
        connectivity=8,
    )
    chieu_cao, chieu_rong = mat_na.shape
    diem_anh_tong = chieu_cao * chieu_rong
    cac_thanh_phan = []

    for nhan_ten in range(1, so_luong):
        dien_tich = int(thong_ke[nhan_ten, cv2.CC_STAT_AREA])
        x = int(thong_ke[nhan_ten, cv2.CC_STAT_LEFT])
        y = int(thong_ke[nhan_ten, cv2.CC_STAT_TOP])
        chieu_rong_hop = int(thong_ke[nhan_ten, cv2.CC_STAT_WIDTH])
        chieu_cao_hop = int(thong_ke[nhan_ten, cv2.CC_STAT_HEIGHT])
        roi = cac_nhan_ten == nhan_ten
        cac_diem = np.argwhere(roi)

        if len(cac_diem) >= 3:
            xy_diem = cac_diem[:, [1, 0]].astype(np.int32).reshape(-1, 1, 2)
            bao = cv2.convexHull(xy_diem)
            dien_tich_bao = float(cv2.contourArea(bao))
            do_dac_loi = float(dien_tich / dien_tich_bao) if dien_tich_bao > 0 else 1.0
        else:
            do_dac_loi = 1.0

        ti_le_ti_le_khung = float(max(chieu_rong_hop, chieu_cao_hop) / max(1, min(chieu_rong_hop, chieu_cao_hop)))
        do_dac = float(dien_tich / max(1, chieu_rong_hop * chieu_cao_hop))
        tuong_phan_cuc_bo = float(
            np.mean(np.abs(trung_binh_cuc_bo[roi].astype(np.float32) - xam[roi].astype(np.float32)))
        ) if roi.any() else 0.0

        if ti_le_ti_le_khung >= 4.0:
            loai = "scratch"
        elif dien_tich < 64 and do_dac >= 0.45:
            loai = "dust"
        elif dien_tich >= max(256, int(0.01 * diem_anh_tong)):
            loai = "peeling"
        else:
            loai = "defect"

        do_tin_cay = float(min(1.0, tuong_phan_cuc_bo / 64.0))
        cac_thanh_phan.append(
            {
                "id": int(nhan_ten),
                "area": dien_tich,
                "bbox": [x, y, chieu_rong_hop, chieu_cao_hop],
                "centroid": [float(trong_tam[nhan_ten, 0]), float(trong_tam[nhan_ten, 1])],
                "aspect_ratio": ti_le_ti_le_khung,
                "extent": do_dac,
                "solidity": do_dac_loi,
                "local_contrast": tuong_phan_cuc_bo,
                "kind": loai,
                "confidence": do_tin_cay,
            }
        )

    return cac_thanh_phan


def _phat_hien_cac_khuyet_diem_thu_cong(
    anh,
    *,
    nguong_toi,
    nguong_sang,
    gian_no,
    bao_gom_cac_vet_xuoc,
    dien_tich_toi_thieu,
    dien_tich_toi_da,
    do_nhay,
    k_tuong_phan,
    do_dac_bui,
    ti_le_dien_tich_tu_nhien,
    thich_nghi,
    tuong_phan_cuc_bo,
    nguong_vet_xuoc,
    kich_thuoc_nhan_vet_xuoc,
    mat_na_duoc_bao_ve,
    ti_le_khung_toi_thieu,
    ti_le_khung_toi_da,
    do_dac_loi_toi_thieu,
    do_dac_loi_toi_da,
    do_dac_toi_thieu,
    do_dac_toi_da,
    tra_ve_cac_chi_tiet,
):
    xam = _sang_xam_thu_cong(anh)
    chieu_cao, chieu_rong = xam.shape
    diem_anh_tong = chieu_cao * chieu_rong

    if dien_tich_toi_da is None:
        dien_tich_toi_da = max(int(dien_tich_toi_thieu) * 4, int(0.05 * diem_anh_tong))

    sigma_cuc_bo = max(3.0, min(chieu_cao, chieu_rong) / 20.0)
    trung_binh_cuc_bo = _lam_mo_thu_cong(xam, sigma_cuc_bo)
    ket_hop = np.zeros((chieu_cao, chieu_rong), dtype=np.uint8)

    if nguong_toi is not None and nguong_toi > 0:
        if thich_nghi:
            if tuong_phan_cuc_bo:
                phuong_sai_cuc_bo = _lam_mo_thu_cong(
                    (xam - trung_binh_cuc_bo) ** 2, sigma_cuc_bo
                )
                std_cuc_bo = np.sqrt(np.maximum(phuong_sai_cuc_bo, 0.0))
                nguong_thich_nghi = np.maximum(12.0, float(k_tuong_phan) * std_cuc_bo)
            else:
                nguong_thich_nghi = max(8.0, float(nguong_toi) * do_nhay * 0.5)
            toi = (xam < int(nguong_toi)) | (
                (trung_binh_cuc_bo - xam) >= nguong_thich_nghi
            )
            toi = toi & (xam < trung_binh_cuc_bo - 3.0)
            toi = toi & (xam < min(int(nguong_toi) * 2, 96))
        else:
            toi = xam < int(nguong_toi)
        ket_hop = np.where(toi, 255, 0).astype(np.uint8)

    if nguong_sang is not None and nguong_sang < 255:
        if thich_nghi:
            if tuong_phan_cuc_bo:
                phuong_sai_cuc_bo = _lam_mo_thu_cong(
                    (xam - trung_binh_cuc_bo) ** 2, sigma_cuc_bo
                )
                std_cuc_bo = np.sqrt(np.maximum(phuong_sai_cuc_bo, 0.0))
                nguong_thich_nghi = np.maximum(12.0, float(k_tuong_phan) * std_cuc_bo)
            else:
                nguong_thich_nghi = max(8.0, (255.0 - float(nguong_sang)) * do_nhay * 0.5)
            noi_bat = dip.mu_tren(_kep_uint8(xam), nhan=5)
            sang = (xam > int(nguong_sang)) | (
                (xam - trung_binh_cuc_bo) >= nguong_thich_nghi
            ) | (noi_bat >= nguong_thich_nghi)
            sang = sang & (xam > trung_binh_cuc_bo + 3.0)
            sang = sang & (xam > max(int(nguong_sang) - 40, 192))
        else:
            sang = xam > int(nguong_sang)
        ket_hop |= np.where(sang, 255, 0).astype(np.uint8)

    if bao_gom_cac_vet_xuoc:
        ket_hop |= phat_hien_cac_vet_xuoc(
            anh,
            kich_thuoc_nhan=kich_thuoc_nhan_vet_xuoc,
            nguong=nguong_vet_xuoc,
            do_nhay=do_nhay,
            cach_cai_dat="manual",
        )

    if mat_na_duoc_bao_ve is not None:
        duoc_bao_ve = chuan_hoa_mat_na(mat_na_duoc_bao_ve, xam.shape)
        ket_hop &= np.bitwise_not(duoc_bao_ve)

    cac_thanh_phan = []
    if np.any(ket_hop):
        cac_nhan_ten, cac_nhom = _cac_thanh_phan_thu_cong(ket_hop)
        del cac_nhan_ten
        da_loc = np.zeros_like(ket_hop)
        for nhan_ten, cac_diem in enumerate(cac_nhom, start=1):
            dac_trung = _dac_trung_thanh_phan_thu_cong(cac_diem, xam, trung_binh_cuc_bo, nhan_ten)
            dien_tich = dac_trung["area"]
            do_dac = dac_trung["extent"]
            do_dac_loi = dac_trung["solidity"]
            ti_le_ti_le_khung = dac_trung["aspect_ratio"]

            if dien_tich < int(dien_tich_toi_thieu) or dien_tich > int(dien_tich_toi_da):
                continue
            if tuong_phan_cuc_bo and dac_trung["local_contrast"] < max(2.0, 6.0 / do_nhay):
                continue
            if ti_le_ti_le_khung < float(ti_le_khung_toi_thieu) or (ti_le_khung_toi_da is not None and ti_le_ti_le_khung > float(ti_le_khung_toi_da)):
                if not (
                    (dien_tich <= 64 and do_dac >= float(do_dac_bui))
                    or (dien_tich >= 256 and do_dac_loi < 0.75)
                ):
                    continue
            if do_dac_loi < float(do_dac_loi_toi_thieu):
                continue
            if do_dac_loi_toi_da is not None and do_dac_loi > float(do_dac_loi_toi_da):
                continue
            if do_dac < float(do_dac_toi_thieu) or do_dac > float(do_dac_toi_da):
                continue
            if 0.9 <= do_dac_loi <= 1.1 and dien_tich > max(64, int(0.02 * diem_anh_tong)):
                continue
            if (
                dien_tich > max(512, int(ti_le_dien_tich_tu_nhien * diem_anh_tong))
                and ti_le_ti_le_khung < 2.5
                and do_dac_loi > 0.4
            ):
                continue
            da_loc[cac_diem[:, 0], cac_diem[:, 1]] = 255

        ket_hop = da_loc
        _, cac_nhom = _cac_thanh_phan_thu_cong(ket_hop)
        cac_thanh_phan = [
            _dac_trung_thanh_phan_thu_cong(cac_diem, xam, trung_binh_cuc_bo, nhan_ten)
            for nhan_ten, cac_diem in enumerate(cac_nhom, start=1)
        ]

    do_tin_cay = np.zeros((chieu_cao, chieu_rong), dtype=np.float32)
    for thanh_phan in cac_thanh_phan:
        x, y, chieu_rong_hop, chieu_cao_hop = thanh_phan["bbox"]
        vung = ket_hop[y:y + chieu_cao_hop, x:x + chieu_rong_hop] > 0
        khoi = do_tin_cay[y:y + chieu_cao_hop, x:x + chieu_rong_hop]
        do_tin_cay[y:y + chieu_cao_hop, x:x + chieu_rong_hop] = np.where(
            vung, thanh_phan["confidence"], khoi
        )

    if gian_no and gian_no > 0:
        ket_hop = dip.phep_gian_no(ket_hop, kich_thuoc_nhan=3, so_vong=int(gian_no))
        do_tin_cay = dip.phep_gian_no(do_tin_cay, kich_thuoc_nhan=3, so_vong=int(gian_no))

    ket_hop = np.where(ket_hop > 0, 255, 0).astype(np.uint8)
    cac_chi_tiet = {
        "mask": ket_hop,
        "confidence_map": do_tin_cay,
        "components": cac_thanh_phan,
        "stats": {
            "num_components": len(cac_thanh_phan),
            "defect_pixels": int(np.count_nonzero(ket_hop)),
            "defect_ratio": float(np.count_nonzero(ket_hop) / diem_anh_tong),
            "image_size": [int(chieu_rong), int(chieu_cao)],
        },
        "parameters": {
            "dark_threshold": nguong_toi,
            "light_threshold": nguong_sang,
            "dilate": gian_no,
            "include_scratches": bao_gom_cac_vet_xuoc,
            "min_area": dien_tich_toi_thieu,
            "max_area": dien_tich_toi_da,
            "contrast_k": k_tuong_phan,
            "dust_extent": do_dac_bui,
            "natural_area_ratio": ti_le_dien_tich_tu_nhien,
            "sensitivity": do_nhay,
            "adaptive": thich_nghi,
            "local_contrast": tuong_phan_cuc_bo,
            "scratch_threshold": nguong_vet_xuoc,
            "scratch_kernel_size": kich_thuoc_nhan_vet_xuoc,
            "protected_mask": mat_na_duoc_bao_ve is not None,
            "min_aspect": ti_le_khung_toi_thieu,
            "max_aspect": ti_le_khung_toi_da,
            "min_solidity": do_dac_loi_toi_thieu,
            "max_solidity": do_dac_loi_toi_da,
            "min_extent": do_dac_toi_thieu,
            "max_extent": do_dac_toi_da,
        },
    }
    if tra_ve_cac_chi_tiet:
        return ket_hop, cac_chi_tiet
    return ket_hop


def phat_hien_cac_khuyet_diem(
    anh,
    nguong_toi=35,
    nguong_sang=235,
    gian_no=2,
    bao_gom_cac_vet_xuoc=True,
    dien_tich_toi_thieu=5,
    dien_tich_toi_da=None,
    do_nhay=1.0,
    k_tuong_phan=2.5,
    do_dac_bui=0.4,
    ti_le_dien_tich_tu_nhien=0.02,
    thich_nghi=True,
    tuong_phan_cuc_bo=True,
    nguong_vet_xuoc=24,
    kich_thuoc_nhan_vet_xuoc=9,
    mat_na_duoc_bao_ve=None,
    ti_le_khung_toi_thieu=2.0,
    ti_le_khung_toi_da=None,
    do_dac_loi_toi_thieu=0.0,
    do_dac_loi_toi_da=None,
    do_dac_toi_thieu=0.0,
    do_dac_toi_da=1.0,
    tra_ve_cac_chi_tiet=False,
    cach_cai_dat="opencv",
):
    _kiem_tra_cach_cai_dat(cach_cai_dat)
    if cach_cai_dat == "manual":
        tham_so_khoa_thu_cong = {
            khoa: gia_tri
            for khoa, gia_tri in locals().items()
            if khoa not in ("anh", "cach_cai_dat")
        }
        return _phat_hien_cac_khuyet_diem_thu_cong(anh, **tham_so_khoa_thu_cong)

    do_nhay = float(max(0.1, do_nhay))
    xam = _sang_xam(anh)
    chieu_cao, chieu_rong = xam.shape
    diem_anh_tong = chieu_cao * chieu_rong

    if dien_tich_toi_da is None:
        dien_tich_toi_da = max(dien_tich_toi_thieu * 4, int(0.05 * diem_anh_tong))

    sigma_cuc_bo = max(3.0, min(chieu_cao, chieu_rong) / 20.0)
    trung_binh_cuc_bo = cv2.GaussianBlur(xam, (0, 0), sigmaX=sigma_cuc_bo)

    ket_hop = np.zeros((chieu_cao, chieu_rong), dtype=np.uint8)

    if nguong_toi is not None and nguong_toi > 0:
        if thich_nghi:
            if tuong_phan_cuc_bo:
                phuong_sai_cuc_bo = cv2.GaussianBlur(
                    (xam.astype(np.float32) - trung_binh_cuc_bo.astype(np.float32)) ** 2,
                    (0, 0),
                    sigmaX=sigma_cuc_bo,
                )
                std_cuc_bo = np.sqrt(np.maximum(phuong_sai_cuc_bo, 0.0))
                nguong_thich_nghi = np.maximum(12.0, float(k_tuong_phan) * std_cuc_bo)
            else:
                nguong_thich_nghi = max(8.0, float(nguong_toi) * do_nhay * 0.5)
            toi = (xam < int(nguong_toi)) | (
                (trung_binh_cuc_bo.astype(np.float32) - xam.astype(np.float32))
                >= nguong_thich_nghi
            )
            toi = toi & (xam.astype(np.float32) < trung_binh_cuc_bo.astype(np.float32) - 3.0)
            toi = toi & (xam.astype(np.int32) < min(int(nguong_toi) * 2, 96))
        else:
            toi = xam < int(nguong_toi)
        ket_hop = cv2.bitwise_or(ket_hop, np.where(toi, 255, 0).astype(np.uint8))

    if nguong_sang is not None and nguong_sang < 255:
        if thich_nghi:
            if tuong_phan_cuc_bo:
                phuong_sai_cuc_bo = cv2.GaussianBlur(
                    (xam.astype(np.float32) - trung_binh_cuc_bo.astype(np.float32)) ** 2,
                    (0, 0),
                    sigmaX=sigma_cuc_bo,
                )
                std_cuc_bo = np.sqrt(np.maximum(phuong_sai_cuc_bo, 0.0))
                nguong_thich_nghi = np.maximum(12.0, float(k_tuong_phan) * std_cuc_bo)
            else:
                nguong_thich_nghi = max(8.0, (255.0 - float(nguong_sang)) * do_nhay * 0.5)
            sang = (xam > int(nguong_sang)) | (
                (xam.astype(np.float32) - trung_binh_cuc_bo.astype(np.float32)) >= nguong_thich_nghi
            )
            sang = sang & (xam.astype(np.float32) > trung_binh_cuc_bo.astype(np.float32) + 3.0)
            sang = sang & (xam.astype(np.int32) > max(int(nguong_sang) - 40, 192))
        else:
            sang = xam > int(nguong_sang)
        ket_hop = cv2.bitwise_or(ket_hop, np.where(sang, 255, 0).astype(np.uint8))

    if bao_gom_cac_vet_xuoc:
        vet_xuoc = phat_hien_cac_vet_xuoc(
            xam,
            kich_thuoc_nhan=kich_thuoc_nhan_vet_xuoc,
            nguong=nguong_vet_xuoc,
            do_nhay=do_nhay,
        )
        ket_hop = cv2.bitwise_or(ket_hop, vet_xuoc)

    if mat_na_duoc_bao_ve is not None:
        duoc_bao_ve = chuan_hoa_mat_na(mat_na_duoc_bao_ve, xam.shape)
        ket_hop = cv2.bitwise_and(ket_hop, cv2.bitwise_not(duoc_bao_ve))

    cac_thanh_phan = []
    if np.any(ket_hop):
        so_luong, cac_nhan_ten, thong_ke, _ = cv2.connectedComponentsWithStats(ket_hop, 8)
        da_loc = np.zeros_like(ket_hop)
        for nhan_ten in range(1, so_luong):
            dien_tich = int(thong_ke[nhan_ten, cv2.CC_STAT_AREA])
            x = int(thong_ke[nhan_ten, cv2.CC_STAT_LEFT])
            y = int(thong_ke[nhan_ten, cv2.CC_STAT_TOP])
            chieu_rong_hop = int(thong_ke[nhan_ten, cv2.CC_STAT_WIDTH])
            chieu_cao_hop = int(thong_ke[nhan_ten, cv2.CC_STAT_HEIGHT])
            roi = cac_nhan_ten == nhan_ten

            if dien_tich < int(dien_tich_toi_thieu):
                continue
            if dien_tich > int(dien_tich_toi_da):
                continue

            ti_le_ti_le_khung = float(max(chieu_rong_hop, chieu_cao_hop) / max(1, min(chieu_rong_hop, chieu_cao_hop)))
            do_dac = float(dien_tich / max(1, chieu_rong_hop * chieu_cao_hop))

            cac_diem = np.argwhere(roi)
            if len(cac_diem) >= 3:
                xy_diem = cac_diem[:, [1, 0]].astype(np.int32).reshape(-1, 1, 2)
                bao = cv2.convexHull(xy_diem)
                dien_tich_bao = float(cv2.contourArea(bao))
                do_dac_loi = float(dien_tich / dien_tich_bao) if dien_tich_bao > 0 else 1.0
            else:
                do_dac_loi = 1.0

            tuong_phan_cuc_bo_thanh_phan = float(
                np.mean(np.abs(trung_binh_cuc_bo[roi].astype(np.float32) - xam[roi].astype(np.float32)))
            )

            if tuong_phan_cuc_bo and tuong_phan_cuc_bo_thanh_phan < max(2.0, 6.0 / do_nhay):
                continue
            if ti_le_ti_le_khung < float(ti_le_khung_toi_thieu) or (ti_le_khung_toi_da is not None and ti_le_ti_le_khung > float(ti_le_khung_toi_da)):
                if not (
                    (dien_tich <= 64 and do_dac >= float(do_dac_bui))
                    or (dien_tich >= 256 and do_dac_loi < 0.75)
                ):
                    continue
            if do_dac_loi < float(do_dac_loi_toi_thieu):
                continue
            if do_dac_loi_toi_da is not None and do_dac_loi > float(do_dac_loi_toi_da):
                continue
            if do_dac < float(do_dac_toi_thieu) or do_dac > float(do_dac_toi_da):
                continue
            if 0.9 <= do_dac_loi <= 1.1 and dien_tich > max(64, int(0.02 * diem_anh_tong)):
                continue
            if (
                dien_tich > max(512, int(ti_le_dien_tich_tu_nhien * diem_anh_tong))
                and ti_le_ti_le_khung < 2.5
                and do_dac_loi > 0.4
            ):
                continue

            da_loc[roi] = 255

        ket_hop = da_loc
        cac_thanh_phan = _dac_trung_thanh_phan(ket_hop, xam, trung_binh_cuc_bo)

    do_tin_cay = np.zeros((chieu_cao, chieu_rong), dtype=np.float32)
    for thanh_phan in cac_thanh_phan:
        x, y, chieu_rong_hop, chieu_cao_hop = thanh_phan["bbox"]
        do_tin_cay[y:y + chieu_cao_hop, x:x + chieu_rong_hop] = np.where(
            ket_hop[y:y + chieu_cao_hop, x:x + chieu_rong_hop] > 0,
            thanh_phan["confidence"],
            do_tin_cay[y:y + chieu_cao_hop, x:x + chieu_rong_hop],
        )

    if gian_no and gian_no > 0:
        ket_hop = mat_na_gian_no(ket_hop, so_vong=int(gian_no), kich_thuoc_nhan=3)
        nhan = np.ones((3, 3), dtype=np.uint8)
        do_tin_cay = cv2.dilate(do_tin_cay, nhan, iterations=int(gian_no))

    ket_hop = chuan_hoa_mat_na(ket_hop, xam.shape)

    cac_chi_tiet = {
        "mask": ket_hop,
        "confidence_map": do_tin_cay,
        "components": cac_thanh_phan,
        "stats": {
            "num_components": len(cac_thanh_phan),
            "defect_pixels": int(np.count_nonzero(ket_hop)),
            "defect_ratio": float(np.count_nonzero(ket_hop) / diem_anh_tong),
            "image_size": [int(chieu_rong), int(chieu_cao)],
        },
        "parameters": {
            "dark_threshold": nguong_toi,
            "light_threshold": nguong_sang,
            "dilate": gian_no,
            "include_scratches": bao_gom_cac_vet_xuoc,
            "min_area": dien_tich_toi_thieu,
            "max_area": dien_tich_toi_da,
            "contrast_k": k_tuong_phan,
            "dust_extent": do_dac_bui,
            "natural_area_ratio": ti_le_dien_tich_tu_nhien,
            "sensitivity": do_nhay,
            "adaptive": thich_nghi,
            "local_contrast": tuong_phan_cuc_bo,
            "scratch_threshold": nguong_vet_xuoc,
            "scratch_kernel_size": kich_thuoc_nhan_vet_xuoc,
            "protected_mask": mat_na_duoc_bao_ve is not None,
            "min_aspect": ti_le_khung_toi_thieu,
            "max_aspect": ti_le_khung_toi_da,
            "min_solidity": do_dac_loi_toi_thieu,
            "max_solidity": do_dac_loi_toi_da,
            "min_extent": do_dac_toi_thieu,
            "max_extent": do_dac_toi_da,
        },
    }

    if tra_ve_cac_chi_tiet:
        return ket_hop, cac_chi_tiet
    return ket_hop


def phat_hien_chi_tiet_khuyet_diem(*tham_so, **tham_so_khoa):
    tham_so_khoa = dict(tham_so_khoa)
    tham_so_khoa["tra_ve_cac_chi_tiet"] = True
    ket_qua = phat_hien_cac_khuyet_diem(*tham_so, **tham_so_khoa)
    if isinstance(ket_qua, tuple):
        return ket_qua[1]
    return ket_qua


def cac_chi_so_do_phan_doan(mat_na_du_doan, mat_na_that_nen):
    da_du_doan = chuan_hoa_mat_na(mat_na_du_doan)
    that = chuan_hoa_mat_na(mat_na_that_nen)
    if da_du_doan.shape != that.shape:
        raise ValueError("Predicted mask and ground truth mask must have the same shape")

    du_doan = da_du_doan > 0
    dung = that > 0
    tp = int(np.logical_and(du_doan, dung).sum())
    fp = int(np.logical_and(du_doan, ~dung).sum())
    ham = int(np.logical_and(~du_doan, dung).sum())
    tn = int(np.logical_and(~du_doan, ~dung).sum())

    do_chinh_xac_duong = float(tp / (tp + fp)) if tp + fp else 0.0
    do_phu = float(tp / (tp + ham)) if tp + ham else 0.0
    f1 = float(2.0 * do_chinh_xac_duong * do_phu / (do_chinh_xac_duong + do_phu)) if do_chinh_xac_duong + do_phu else 0.0
    iou = float(tp / (tp + fp + ham)) if tp + fp + ham else 1.0
    do_chinh_xac = float((tp + tn) / du_doan.size) if du_doan.size else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": ham,
        "tn": tn,
        "precision": do_chinh_xac_duong,
        "recall": do_phu,
        "f1": f1,
        "iou": iou,
        "accuracy": do_chinh_xac,
    }


def cac_chi_so_do_khuyet_diem(*tham_so, **tham_so_khoa):
    return cac_chi_so_do_phan_doan(*tham_so, **tham_so_khoa)


def cac_chi_so_do_phat_hien_khuyet_diem(*tham_so, **tham_so_khoa):
    return cac_chi_so_do_phan_doan(*tham_so, **tham_so_khoa)


def tinh_cac_chi_so_do_khuyet_diem(*tham_so, **tham_so_khoa):
    return cac_chi_so_do_phan_doan(*tham_so, **tham_so_khoa)


def cac_chi_so_do_mat_na(*tham_so, **tham_so_khoa):
    return cac_chi_so_do_phan_doan(*tham_so, **tham_so_khoa)


def gop_cac_mat_na(mat_na_co_so, mat_na_sua, che_do="replace"):
    co_so = chuan_hoa_mat_na(mat_na_co_so)
    sua = chuan_hoa_mat_na(mat_na_sua, co_so.shape)
    if che_do == "add":
        return np.where((co_so > 0) | (sua > 0), 255, 0).astype(np.uint8)
    if che_do == "subtract":
        return np.where((co_so > 0) & (sua == 0), 255, 0).astype(np.uint8)
    if che_do == "replace":
        return sua.copy()
    raise ValueError(f"Che do gop mask khong ho tro: {che_do}")


def ap_dung_co_ve(mat_na, cac_diem, ban_kinh=5, che_do="add"):
    ket_qua = chuan_hoa_mat_na(mat_na)
    if not cac_diem:
        return ket_qua
    ban_kinh = max(1, int(ban_kinh))
    for diem in cac_diem:
        x, y = int(diem[0]), int(diem[1])
        if che_do == "add":
            cv2.circle(ket_qua, (x, y), ban_kinh, 255, thickness=-1)
        elif che_do == "erase":
            cv2.circle(ket_qua, (x, y), ban_kinh, 0, thickness=-1)
        else:
            raise ValueError(f"Che do ve khong ho tro: {che_do}")
    return ket_qua


def mat_na_vung_mat(anh, ti_le=1.0):
    """Heuristic vung trung tam, khong phai phat hien khuon mat chinh xac."""
    xam = _sang_xam(anh)
    chieu_cao, chieu_rong = xam.shape
    mat_na = np.zeros((chieu_cao, chieu_rong), dtype=np.uint8)
    x0 = int(chieu_rong * 0.25)
    x1 = int(chieu_rong * 0.75)
    y0 = int(chieu_cao * 0.15)
    y1 = int(chieu_cao * 0.85)
    mat_na[y0:y1, x0:x1] = 255
    if ti_le != 1.0:
        mat_na = cv2.resize(mat_na, None, fx=ti_le, fy=ti_le, interpolation=cv2.INTER_NEAREST)
        mat_na = cv2.resize(mat_na, (chieu_rong, chieu_cao), interpolation=cv2.INTER_NEAREST)
    return mat_na
