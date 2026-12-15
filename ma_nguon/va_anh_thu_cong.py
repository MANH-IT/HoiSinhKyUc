"""Thuat toan inpainting tu cai bang NumPy/heapq, khong goi cv2.

Tai lieu tham khao:
- Alexandru Telea, "An Image Inpainting Technique Based on the Fast Marching
  Method", Journal of Graphic Tools 9(1), 2004.
- Antonio Criminisi, Patrick Perez, Kentaro Toyama, "Region Filling and
  Object Removal by Exemplar-Based Image Inpainting", IEEE Transactions on
  Image Processing 13(9), 2004.
- Khuechech tan nhiet / phuong trinh Laplace, Joseph Fourier, "Theorie
  analytique de la chaleur", 1822 (moc so sanh don gian).
"""

import heapq
import math

import numpy as np

DA_BIET = 0
DAI = 1
BEN_TRONG = 2

_4_LAN_CAN = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _chuan_bi(anh, mat_na):
    mang = np.asarray(anh)
    if mang.ndim not in (2, 3):
        raise ValueError("Anh phai la anh xam (H,W) hoac mau (H,W,C)")
    nhi_phan = np.asarray(mat_na)
    if nhi_phan.ndim == 3:
        nhi_phan = np.max(nhi_phan, axis=2)
    if nhi_phan.shape != mang.shape[:2]:
        raise ValueError("Mask phai cung kich thuc voi anh")
    return mang, mang.astype(np.float64), nhi_phan > 0


def _phuc_che(cac_gia_tri, nguon):
    if np.issubdtype(nguon.dtype, np.integer):
        thong_tin = np.iinfo(nguon.dtype)
        return np.clip(np.rint(cac_gia_tri), thong_tin.min, thong_tin.max).astype(nguon.dtype)
    return cac_gia_tri.astype(nguon.dtype, copy=False)


def _ung_vien_eikonal(y, x, thoi_gian, trang_thai):
    """Giai |grad T| = 1 bang cong thuc 1D cho 2 truc ke nhau."""
    doc = [
        thoi_gian[ny, nx]
        for ny, nx in ((y - 1, x), (y + 1, x))
        if 0 <= ny < thoi_gian.shape[0] and 0 <= nx < thoi_gian.shape[1] and trang_thai[ny, nx] == DA_BIET
    ]
    ngang = [
        thoi_gian[ny, nx]
        for ny, nx in ((y, x - 1), (y, x + 1))
        if 0 <= ny < thoi_gian.shape[0] and 0 <= nx < thoi_gian.shape[1] and trang_thai[ny, nx] == DA_BIET
    ]
    a = min(doc) if doc else np.inf
    b = min(ngang) if ngang else np.inf
    if np.isinf(a) and np.isinf(b):
        return np.inf
    if np.isinf(a):
        return b + 1.0
    if np.isinf(b):
        return a + 1.0
    hieu = abs(a - b)
    if hieu >= 1.0:
        return min(a, b) + 1.0
    return 0.5 * (a + b + np.sqrt(2.0 - hieu * hieu))


def _gradient_thoi_gian(thoi_gian, trang_thai, y, x):
    chieu_cao, chieu_rong = thoi_gian.shape
    gy = 0.0
    gx = 0.0
    if y > 0 and y + 1 < chieu_cao and trang_thai[y - 1, x] == DA_BIET and trang_thai[y + 1, x] == DA_BIET:
        gy = (thoi_gian[y + 1, x] - thoi_gian[y - 1, x]) * 0.5
    elif y > 0 and trang_thai[y - 1, x] == DA_BIET:
        gy = thoi_gian[y, x] - thoi_gian[y - 1, x]
    elif y + 1 < chieu_cao and trang_thai[y + 1, x] == DA_BIET:
        gy = thoi_gian[y + 1, x] - thoi_gian[y, x]
    if x > 0 and x + 1 < chieu_rong and trang_thai[y, x - 1] == DA_BIET and trang_thai[y, x + 1] == DA_BIET:
        gx = (thoi_gian[y, x + 1] - thoi_gian[y, x - 1]) * 0.5
    elif x > 0 and trang_thai[y, x - 1] == DA_BIET:
        gx = thoi_gian[y, x] - thoi_gian[y, x - 1]
    elif x + 1 < chieu_rong and trang_thai[y, x + 1] == DA_BIET:
        gx = thoi_gian[y, x + 1] - thoi_gian[y, x]
    chuan_hoa = np.hypot(gy, gx)
    if chuan_hoa <= 1e-12:
        return 0.0, 0.0
    return gy / chuan_hoa, gx / chuan_hoa


def _gradient_anh(anh, trang_thai, y, x, cac_kenh):
    chieu_cao, chieu_rong = anh.shape[:2]
    gradient_y = np.zeros(cac_kenh, dtype=np.float64)
    gradient_x = np.zeros(cac_kenh, dtype=np.float64)
    if y > 0 and y + 1 < chieu_cao and trang_thai[y - 1, x] == DA_BIET and trang_thai[y + 1, x] == DA_BIET:
        gradient_y += (anh[y + 1, x] - anh[y - 1, x]) * 0.5
    elif y > 0 and trang_thai[y - 1, x] == DA_BIET:
        gradient_y += anh[y, x] - anh[y - 1, x]
    elif y + 1 < chieu_cao and trang_thai[y + 1, x] == DA_BIET:
        gradient_y += anh[y + 1, x] - anh[y, x]
    if x > 0 and x + 1 < chieu_rong and trang_thai[y, x - 1] == DA_BIET and trang_thai[y, x + 1] == DA_BIET:
        gradient_x += (anh[y, x + 1] - anh[y, x - 1]) * 0.5
    elif x > 0 and trang_thai[y, x - 1] == DA_BIET:
        gradient_x += anh[y, x] - anh[y, x - 1]
    elif x + 1 < chieu_rong and trang_thai[y, x + 1] == DA_BIET:
        gradient_x += anh[y, x + 1] - anh[y, x]
    return gradient_y, gradient_x


_K, _B, _I = 0, 1, 2
_VO_CUC_FMM = 1.0e6


def _gian_no4(nhi_phan):
    """Gian no 3x3 cho mask nhi phan (NumPy thuan)."""
    da_dem = np.pad(nhi_phan, 1, mode="constant")
    ra = np.zeros_like(nhi_phan)
    for dy in range(3):
        for dx in range(3):
            ra |= da_dem[dy:dy + nhi_phan.shape[0], dx:dx + nhi_phan.shape[1]]
    return ra


def _giai_eikonal(T, co, y1, x1, y2, x2):
    """Nghiem cua |grad T| = 1 tu hai lang gieng vuong goc (cong thuc Telea)."""
    h, w = T.shape
    if not (0 <= y1 < h and 0 <= x1 < w and 0 <= y2 < h and 0 <= x2 < w):
        return _VO_CUC_FMM
    t1 = T[y1, x1] if co[y1, x1] != _I else _VO_CUC_FMM
    t2 = T[y2, x2] if co[y2, x2] != _I else _VO_CUC_FMM
    if t1 < _VO_CUC_FMM and t2 < _VO_CUC_FMM:
        d = 2.0 - (t1 - t2) ** 2
        if d > 0.0:
            r = math.sqrt(d)
            s = (t1 + t2 - r) / 2.0
            if s >= t1 and s >= t2:
                return s
            s += r
            if s >= t1 and s >= t2:
                return s
        return _VO_CUC_FMM
    if t1 < _VO_CUC_FMM:
        return 1.0 + t1
    if t2 < _VO_CUC_FMM:
        return 1.0 + t2
    return _VO_CUC_FMM


def _t_dao_ham(T, co, y, x):
    """Gradient cua ham khoang cach T tai (y, x) (phap tuyen cua bien song)."""
    h, w = T.shape
    gy = gx = 0.0
    phong_len = co[y - 1, x] != _I if y > 0 else False
    dn = co[y + 1, x] != _I if y < h - 1 else False
    lf = co[y, x - 1] != _I if x > 0 else False
    rt = co[y, x + 1] != _I if x < w - 1 else False
    if phong_len and dn:
        gy = (T[y + 1, x] - T[y - 1, x]) * 0.5
    elif dn:
        gy = T[y + 1, x] - T[y, x]
    elif phong_len:
        gy = T[y, x] - T[y - 1, x]
    if lf and rt:
        gx = (T[y, x + 1] - T[y, x - 1]) * 0.5
    elif rt:
        gx = T[y, x + 1] - T[y, x]
    elif lf:
        gx = T[y, x] - T[y, x - 1]
    return gy, gx


def _diem_va_anh(hinh_anh, T, co, y, x, cac_do_doi, ban_kinh, dung_gradient=False):
    """Uoc luong I(p) = sum_q w(p,q) [I(q) + grad I(q) . (p - q)] / sum_q w(p,q)
    voi w = dir * dst * lev (Telea 2004, phuong trinh 6-8).

    dir = |<p - q, N(p)>| / |p - q|  (N = grad T: huong phap tuyen cua song)
    dst = 1 / |p - q|^3                (nhu ban cai dat tham chieu cua OpenCV)
    lev = 1 / (1 + |T(q) - T(p)|)
    use_gradient=False bo so hang ngoai suy grad I (thi nghiem cho thay so hang
    nay gay vuot dinh tren vet xuoc mong, PSNR giam ~2-3 dB)."""
    h, w = T.shape
    oy, ox = cac_do_doi[:, 0], cac_do_doi[:, 1]
    qy, qx = y + oy, x + ox
    ben_trong = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
    qy, qx, ry, rx = qy[ben_trong], qx[ben_trong], -oy[ben_trong], -ox[ben_trong]  # r = p - q
    da_biet = co[qy, qx] != _I
    if not np.any(da_biet):
        return None
    qy, qx, ry, rx = qy[da_biet], qx[da_biet], ry[da_biet], rx[da_biet]

    ny, nx = _t_dao_ham(T, co, y, x)
    khoang_cach2 = ry * ry + rx * rx
    khoang_cach = np.sqrt(khoang_cach2)
    thu_muc_w = np.abs((ry * ny + rx * nx) / khoang_cach)
    thu_muc_w = np.where(thu_muc_w == 0.0, 1e-6, thu_muc_w)
    dich_w = 1.0 / (khoang_cach2 * khoang_cach)                          # d0 = 1
    levin_w = 1.0 / (1.0 + np.abs(T[qy, qx] - T[y, x]))     # T0 = 1
    trong_so = thu_muc_w * dich_w * levin_w
    cac_gia_tri_tam = hinh_anh[qy, qx]                                     # (n, c)
    if not dung_gradient:
        return (trong_so[:, None] * cac_gia_tri_tam).sum(axis=0) / trong_so.sum()

    # Gradient anh tai q bang sai phan, chi dung lang gieng da biet.
    def _da_biet(yy, xx):
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yy_c, xx_c = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
        return ok & (co[yy_c, xx_c] != _I), yy_c, xx_c

    ok_d, yd, xd = _da_biet(qy + 1, qx)
    ok_u, yu, xu = _da_biet(qy - 1, qx)
    ok_r, yr, xr = _da_biet(qy, qx + 1)
    ok_l, yl, xl = _da_biet(qy, qx - 1)
    gy = np.where((ok_d & ok_u)[:, None], (hinh_anh[yd, xd] - hinh_anh[yu, xu]) * 0.5,
                  np.where(ok_d[:, None], hinh_anh[yd, xd] - cac_gia_tri_tam,
                           np.where(ok_u[:, None], cac_gia_tri_tam - hinh_anh[yu, xu], 0.0)))
    gx = np.where((ok_r & ok_l)[:, None], (hinh_anh[yr, xr] - hinh_anh[yl, xl]) * 0.5,
                  np.where(ok_r[:, None], hinh_anh[yr, xr] - cac_gia_tri_tam,
                           np.where(ok_l[:, None], cac_gia_tri_tam - hinh_anh[yl, xl], 0.0)))
    uoc_luong = cac_gia_tri_tam + gy * ry[:, None] + gx * rx[:, None]
    return (trong_so[:, None] * uoc_luong).sum(axis=0) / trong_so.sum()


def va_anh_fmm(anh, mat_na, ban_kinh=3, dung_gradient=False):
    """Va anh bang Fast Marching Method (Telea 2004).

    Vung can va Omega duoc lap day tu bien vao trong theo thu tu tang dan cua
    khoang cach T (nghiem phuong trinh Eikonal |grad T| = 1). Moi pixel moi
    duoc uoc luong tu cac pixel da biet trong ban kinh `radius`.
    Tra ve anh cung dtype va kich thuoc voi anh vao.
    """
    mang = np.asarray(anh)
    nhi_phan = np.asarray(mat_na) > 0
    if nhi_phan.ndim == 3:
        nhi_phan = nhi_phan[:, :, 0]
    if nhi_phan.shape != mang.shape[:2]:
        raise ValueError("Mask phai cung kich thuoc voi anh")
    if not np.any(nhi_phan):
        return mang.copy()

    hinh_anh = mang.astype(np.float64)
    don = hinh_anh.ndim == 2
    if don:
        hinh_anh = hinh_anh[:, :, None]
    h, w = nhi_phan.shape

    co = np.where(nhi_phan, _I, _K).astype(np.int8)
    T = np.where(nhi_phan, _VO_CUC_FMM, 0.0)
    # Dai bien ban dau: pixel da biet nam ke vung hong.
    da_mo_rong = _gian_no4(nhi_phan)
    dai = da_mo_rong & ~nhi_phan
    co[dai] = _B
    dong = [(0.0, int(y), int(x)) for y, x in zip(*np.nonzero(dai))]
    heapq.heapify(dong)

    r = int(ban_kinh)
    luoi = np.mgrid[-r:r + 1, -r:r + 1].reshape(2, -1).T
    cac_do_doi = luoi[(luoi[:, 0] ** 2 + luoi[:, 1] ** 2 <= r * r) & np.any(luoi != 0, axis=1)]

    cac_lan_can = ((-1, 0), (0, -1), (1, 0), (0, 1))
    while dong:
        _, y, x = heapq.heappop(dong)
        if co[y, x] == _K:
            continue
        co[y, x] = _K
        for dy, dx in cac_lan_can:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or co[ny, nx] != _I:
                continue
            t = min(
                _giai_eikonal(T, co, ny - 1, nx, ny, nx - 1),
                _giai_eikonal(T, co, ny + 1, nx, ny, nx + 1),
                _giai_eikonal(T, co, ny - 1, nx, ny, nx + 1),
                _giai_eikonal(T, co, ny + 1, nx, ny, nx - 1),
            )
            T[ny, nx] = t
            gia_tri = _diem_va_anh(hinh_anh, T, co, ny, nx, cac_do_doi, r, dung_gradient)
            if gia_tri is not None:
                hinh_anh[ny, nx] = gia_tri
            co[ny, nx] = _B
            heapq.heappush(dong, (t, ny, nx))

    ra = hinh_anh[:, :, 0] if don else hinh_anh
    if mang.dtype == np.uint8:
        return np.clip(np.rint(ra), 0, 255).astype(np.uint8)
    return ra.astype(mang.dtype)


def _bat_ky_lan_can(mat_na):
    da_dem = np.pad(mat_na, 1, mode="constant", constant_values=False)
    return (
        da_dem[:-2, 1:-1]
        | da_dem[2:, 1:-1]
        | da_dem[1:-1, :-2]
        | da_dem[1:-1, 2:]
    )


def _truong_gradient(cac_gia_tri):
    da_dem = np.pad(cac_gia_tri, 1, mode="edge")
    gy = (da_dem[2:, 1:-1] - da_dem[:-2, 1:-1]) * 0.5
    gx = (da_dem[1:-1, 2:] - da_dem[1:-1, :-2]) * 0.5
    return gx, gy


def va_anh_mau_ghep(anh, mat_na, kich_thuoc_manh=9, ban_kinh_tim_kiem=15, alpha=0.225):
    """Criminisi 2004: uu tien P(p) = C(p) . D(p), D = |gradI_perp . n| / alpha.

    Cong thuc chinh:
      D(p) = |(-grad_y I, grad_x I) . n_p| / alpha
      P(p) = C(p) . D(p)
      q* = argmin_q SSD(I_patch(p), I_patch(q)) tren cac patch q hop le
      C(p') = C(p) cho cac pixel p' duoc dien vao tu patch q*.

    SSD duoc tinh vector hoa tren mot cua so tim kiem gioi han boi
    search_radius de chay duoc tren CPU.

    Criminisi, Perez, Toyama, IEEE TIP 13(9), 2004.
    """
    nguon, thuc_anh, khong_ro = _chuan_bi(anh, mat_na)
    if not np.any(khong_ro):
        return nguon.copy()

    chieu_cao, chieu_rong = thuc_anh.shape[:2]
    cac_kenh = 1 if thuc_anh.ndim == 2 else thuc_anh.shape[2]
    lam_viec = thuc_anh.reshape(chieu_cao, chieu_rong, cac_kenh).copy()
    da_biet = ~khong_ro
    do_tin_cay = da_biet.astype(np.float64)
    kich_thuoc_manh = max(3, int(kich_thuoc_manh) | 1)
    nua = kich_thuoc_manh // 2
    ban_kinh = max(kich_thuoc_manh, int(ban_kinh_tim_kiem))
    da_dem = np.pad(lam_viec, ((nua, nua), (nua, nua), (0, 0)), mode="edge")
    cac_cua_so = np.lib.stride_tricks.sliding_window_view(
        da_dem, (kich_thuoc_manh, kich_thuoc_manh), axis=(0, 1)
    )
    da_biet_da_dem = np.pad(da_biet, nua, mode="constant", constant_values=False)
    cac_cua_so_da_biet = np.lib.stride_tricks.sliding_window_view(
        da_biet_da_dem, (kich_thuoc_manh, kich_thuoc_manh), axis=(0, 1)
    )
    cac_cua_so_hop_le = np.all(cac_cua_so_da_biet, axis=(-2, -1))

    while np.any(khong_ro):
        truoc = khong_ro & _bat_ky_lan_can(da_biet)
        if not np.any(truoc):
            lam_viec = va_anh_khuech_tan(
                lam_viec.reshape(thuc_anh.shape), khong_ro, so_vong=25
            ).astype(np.float64).reshape(chieu_cao, chieu_rong, cac_kenh)
            break

        gx, gy = _truong_gradient(lam_viec.mean(axis=2))
        ngx, ngy = _truong_gradient(da_biet.astype(np.float64))
        chuan_hoa = np.hypot(ngx, ngy)
        chuan_hoa_an_toan = np.where(chuan_hoa > 1e-12, chuan_hoa, 1.0)
        du_lieu = np.abs(-gy * ngx / chuan_hoa_an_toan + gx * ngy / chuan_hoa_an_toan) / alpha
        do_tin_cay_da_dem = np.pad(do_tin_cay, nua, mode="constant", constant_values=0.0)
        cac_cua_so_do_tin_cay = np.lib.stride_tricks.sliding_window_view(
            do_tin_cay_da_dem, (kich_thuoc_manh, kich_thuoc_manh), axis=(0, 1)
        )
        do_tin_cay_manh = np.mean(cac_cua_so_do_tin_cay, axis=(-2, -1))
        uu_tien = np.where(truoc, do_tin_cay_manh * du_lieu, -np.inf)
        vi_tri = np.unravel_index(np.argmax(uu_tien), uu_tien.shape)
        py, px = int(vi_tri[0]), int(vi_tri[1])
        do_tin_cay_muc_tieu = float(do_tin_cay_manh[py, px])

        y0, y1 = max(0, py - ban_kinh), min(chieu_cao, py + ban_kinh + 1)
        x0, x1 = max(0, px - ban_kinh), min(chieu_rong, px + ban_kinh + 1)
        cac_ung_vien = cac_cua_so[y0:y1, x0:x1]
        hop_le_ung_vien = cac_cua_so_hop_le[y0:y1, x0:x1]

        muc_tieu = cac_cua_so[py, px]
        hop_le_muc_tieu = cac_cua_so_da_biet[py, px]
        hieu = cac_ung_vien - muc_tieu
        so_luong = max(1, int(np.count_nonzero(hop_le_muc_tieu)) * cac_kenh)
        cac_diem_so = np.sum(
            np.sum(hieu * hieu * hop_le_muc_tieu, axis=(-1, -2)), axis=-1
        ) / so_luong
        cac_diem_so = np.where(hop_le_ung_vien, cac_diem_so, np.inf)

        if not np.any(np.isfinite(cac_diem_so)):
            lam_viec = va_anh_khuech_tan(
                lam_viec.reshape(thuc_anh.shape), khong_ro, so_vong=25
            ).astype(np.float64).reshape(chieu_cao, chieu_rong, cac_kenh)
            break

        chi_so_cuc_bo = np.unravel_index(np.argmin(cac_diem_so), cac_diem_so.shape)
        qy, qx = y0 + int(chi_so_cuc_bo[0]), x0 + int(chi_so_cuc_bo[1])
        manh_nguon = cac_cua_so[qy, qx]
        y_do_doi, x_do_doi = np.nonzero(~cac_cua_so_da_biet[py, px])
        da_sao_chep = 0
        for oy, ox in zip(y_do_doi, x_do_doi):
            ty, tx = py + oy - nua, px + ox - nua
            sy, sx = qy + oy - nua, qx + ox - nua
            if 0 <= ty < chieu_cao and 0 <= tx < chieu_rong and 0 <= sy < chieu_cao and 0 <= sx < chieu_rong:
                lam_viec[ty, tx] = manh_nguon[:, oy, ox]
                do_tin_cay[ty, tx] = do_tin_cay_muc_tieu
                da_biet[ty, tx] = True
                khong_ro[ty, tx] = False
                da_sao_chep += 1
        if da_sao_chep == 0:
            khong_ro[py, px] = False
            da_biet[py, px] = True

    ket_qua = lam_viec.reshape(thuc_anh.shape)
    return _phuc_che(ket_qua, nguon)


def va_anh_khuech_tan(anh, mat_na, so_vong=300):  # Chan & Shen 2002, harmonic inpainting
    """Khuechech tan nhiet / harmonic: dI/dt = lap(I), lap(I)=0 o trang thai on dinh.

    Cong thuc cap nhat Jacobi:
      I_{t+1}(p) = (1/4) [I_t(p+ey) + I_t(p-ey) + I_t(p+ex) + I_t(p-ex)]
    chi cap nhat tren mask; bien duoc xu ly bang padding edge.

    Fourier, "Theorie analytique de la chaleur", 1822 (moc so sanh don gian).
    """
    nguon, lam_viec, khong_ro = _chuan_bi(anh, mat_na)
    if not np.any(khong_ro):
        return nguon.copy()

    phang = lam_viec.reshape(lam_viec.shape[0], lam_viec.shape[1], -1)
    for _ in range(max(1, int(so_vong))):
        da_dem = np.pad(phang, ((1, 1), (1, 1), (0, 0)), mode="edge")
        trung_binh = (
            da_dem[:-2, 1:-1]
            + da_dem[2:, 1:-1]
            + da_dem[1:-1, :-2]
            + da_dem[1:-1, 2:]
        ) * 0.25
        phang[khong_ro] = trung_binh[khong_ro]
    return _phuc_che(phang.reshape(lam_viec.shape), nguon)
