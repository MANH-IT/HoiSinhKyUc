"""Phong to anh tu cai dat: noi suy bicubic (Keys 1981) va sieu phan giai
lap chieu nguoc (Iterative Back-Projection, Irani & Peleg 1991).

Khong goi cv2.resize. Noi suy duoc thuc hien tach rieng theo hang/cot
bang ma tran tro trong so (resampling matrix) -> nhanh va de kiem chung.
Ma tran luu dang thua scipy.sparse.csr_matrix: moi hang chi co toi da 4 phan
tu khac 0 (4 diem lan can cua nhan Keys), nen bo nho va phep nhan tuyen tinh
theo so pixel thay vi binh phuong.
"""

import numpy as np
from scipy import sparse

from ma_nguon import dip


def _nhan_khoa(x, a=-0.5):
    """Nhan bicubic Keys: W(x) = (a+2)|x|^3 - (a+3)|x|^2 + 1        |x| <= 1
                                  a|x|^3 - 5a|x|^2 + 8a|x| - 4a       1 < |x| < 2"""
    x = np.abs(x)
    ra = np.zeros_like(x)
    m1 = x <= 1
    m2 = (x > 1) & (x < 2)
    ra[m1] = (a + 2) * x[m1] ** 3 - (a + 3) * x[m1] ** 2 + 1
    ra[m2] = a * x[m2] ** 3 - 5 * a * x[m2] ** 2 + 8 * a * x[m2] - 4 * a
    return ra


def _ma_tran_lay_mau_lai(n_vao, n_ra, a=-0.75):
    """Ma tran M (n_out x n_in) sao cho y = M x. Can tam pixel nhu OpenCV:
    x_src = (x_dst + 0.5) * n_in / n_out - 0.5; bien xu ly bang lap lai pixel.
    Tra ve scipy.sparse.csr_matrix, moi hang <= 4 phan tu khac 0 (cac chi so
    bi kep o bien duoc cong don vao cung mot cot)."""
    ti_le = n_vao / n_ra
    cac_tam = (np.arange(n_ra) + 0.5) * ti_le - 0.5
    co_so = np.floor(cac_tam).astype(int)
    nhip = np.arange(-1, 3)
    chi_so = co_so[:, None] + nhip[None, :]
    trong_so = _nhan_khoa(cac_tam[:, None] - chi_so, a)
    cac_hang = np.repeat(np.arange(n_ra), nhip.size)
    cac_cot = np.clip(chi_so, 0, n_vao - 1).ravel()
    # coo -> csr cong don cac phan tu trung (row, col) o bien.
    return sparse.coo_matrix((trong_so.ravel(), (cac_hang, cac_cot)), shape=(n_ra, n_vao)).tocsr()


def _ap_dung_tach_duoc(My, Mx, nguon):
    """Tinh My . I . Mx^T cho anh 2D hoac tung kenh cua anh 3D (My, Mx thua)."""
    if nguon.ndim == 2:
        return np.asarray((My @ (Mx @ nguon.T).T))
    h, w, c = nguon.shape
    cac_hang = My @ nguon.reshape(h, w * c)                       # (out_h, w*c)
    cac_hang = cac_hang.reshape(-1, w, c).transpose(1, 0, 2)        # (w, out_h, c)
    ra = Mx @ cac_hang.reshape(w, -1)                          # (out_w, out_h*c)
    return ra.reshape(Mx.shape[0], -1, c).transpose(1, 0, 2)


def _ma_tran_trung_binh_khoi(n, ti_le):
    """Ma tran thua (n//scale x n) lay trung binh tung khoi `scale` pixel."""
    n_ra = n // ti_le
    cac_hang = np.repeat(np.arange(n_ra), ti_le)
    cac_cot = np.arange(n_ra * ti_le)
    du_lieu = np.full(cac_cot.size, 1.0 / ti_le)
    return sparse.csr_matrix((du_lieu, (cac_hang, cac_cot)), shape=(n_ra, n))


def doi_kich_thuoc_bicubic(anh, h_ra, w_ra, a=-0.75):
    """Noi suy bicubic tach bien: I' = M_y . I . M_x^T (tung kenh).
    a = -0.75 trung voi OpenCV INTER_CUBIC; a = -0.5 la gia tri Keys de xuat."""
    mang = np.asarray(anh)
    nguon = mang.astype(np.float64)
    My = _ma_tran_lay_mau_lai(nguon.shape[0], int(h_ra), a)
    Mx = _ma_tran_lay_mau_lai(nguon.shape[1], int(w_ra), a)
    ra = _ap_dung_tach_duoc(My, Mx, nguon)
    if mang.dtype == np.uint8:
        return np.clip(np.rint(ra), 0, 255).astype(np.uint8)
    return ra


def lam_suy_giam(anh, ti_le=2, sigma=1.0):
    """Mo hinh suy giam: lam mo Gauss roi lay trung binh khoi scale x scale."""
    nguon = np.asarray(anh, dtype=np.float64)
    kich_thuoc = int(2 * round(3 * sigma) + 1)
    da_lam_mo = dip.lam_mo_gauss_thuc(nguon, kich_thuoc=kich_thuoc, sigma=sigma) if sigma > 0 else nguon
    # Lay trung binh khoi scale x scale bang hai ma tran thua (thu nho tach bien).
    Dy = _ma_tran_trung_binh_khoi(nguon.shape[0], ti_le)
    Dx = _ma_tran_trung_binh_khoi(nguon.shape[1], ti_le)
    return _ap_dung_tach_duoc(Dy, Dx, da_lam_mo)


def phong_to_ibp(anh, ti_le=2, so_vong=10, buoc_nhay=1.0, sigma=1.0):
    """Iterative Back-Projection:
        X_0     = bicubic(Y)
        X_{n+1} = X_n + step * bicubic( Y - D(X_n) )
    voi D la mo hinh suy giam (mo Gauss + lay mau xuong). Sai so tai do phan
    giai thap duoc "chieu nguoc" len anh lon cho den khi D(X) ~ Y.
    """
    mang = np.asarray(anh)
    Y = mang.astype(np.float64)
    h_ra, w_ra = Y.shape[0] * ti_le, Y.shape[1] * ti_le
    X = doi_kich_thuoc_bicubic(Y, h_ra, w_ra)
    for _ in range(int(so_vong)):
        loi = Y - lam_suy_giam(X, ti_le, sigma)
        X = X + buoc_nhay * doi_kich_thuoc_bicubic(loi, h_ra, w_ra)
    if mang.dtype == np.uint8:
        return np.clip(np.rint(X), 0, 255).astype(np.uint8)
    return X
