"""To mau anh xam bang toi uu hoa co huong dan (Levin, Lischinski & Weiss,
"Colorization using Optimization", SIGGRAPH 2004).

Gia thiet: hai pixel lan can co do sang Y gan nhau thi co mau (U, V) gan
nhau. Nguoi dung chi ve vai net mau (scribble) tren vung da, toc, quan phuc,
nen...; thuat toan lan truyen mau ra toan anh bang cach giai he tuyen tinh
thua:  min_U  sum_r ( U(r) - sum_{s in N(r)} w_rs U(s) )^2
      voi rang buoc U(r) = U_scribble(r) tai cac pixel co net ve.
Trong so w_rs = exp(-(Y(r) - Y(s))^2 / (2 sigma_r^2)), chuan hoa tong = 1.

Do sang Y cua anh goc duoc giu nguyen tuyet doi -> khong lam thay doi
cau truc khuon mat (khac voi mo hinh sinh anh).
"""

import json

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Ma tran RGB -> YUV (BT.601) va nghich dao.
_RGB2YUV = np.array([
    [0.299, 0.587, 0.114],
    [-0.14713, -0.28886, 0.436],
    [0.615, -0.51499, -0.10001],
])
_YUV2RGB = np.linalg.inv(_RGB2YUV)


def bgr_sang_yuv(bgr):
    rgb = np.asarray(bgr, dtype=np.float64)[..., ::-1] / 255.0
    return rgb @ _RGB2YUV.T


def yuv_sang_bgr(yuv):
    rgb = np.asarray(yuv) @ _YUV2RGB.T
    return np.clip(np.rint(rgb[..., ::-1] * 255.0), 0, 255).astype(np.uint8)


def _ma_tran_lien_ket(Y, mat_na_net_ve, cua_so=1, eps=2e-6):
    """Xay ma tran A = I - W (bo cac hang cua pixel co net ve -> hang don vi)."""
    h, w = Y.shape
    n = h * w
    chi_so = np.arange(n).reshape(h, w)
    dem = np.pad(Y, cua_so, mode="edge")
    chi_so_dem = np.pad(chi_so, cua_so, mode="edge")

    # Phuong sai cuc bo trong cua so (2*window+1)^2 -> sigma_r^2.
    cac_dich_chuyen = []
    for dy in range(-cua_so, cua_so + 1):
        for dx in range(-cua_so, cua_so + 1):
            cac_dich_chuyen.append(dem[cua_so + dy:cua_so + dy + h, cua_so + dx:cua_so + dx + w])
    chong = np.stack(cac_dich_chuyen, axis=0)
    phuong_sai = chong.var(axis=0) * 0.6
    # Theo ma nguon goc cua Levin: sigma^2 >= -min_s (Y_s - Y_r)^2 / ln(0.01)
    # de lang gieng gan nhat luon co trong so >= 0.01; va sigma^2 >= eps.
    tam = (2 * cua_so + 1) ** 2 // 2
    cac_lan_can = np.delete(chong, tam, axis=0)
    phat_trien_toi_thieu = np.min((cac_lan_can - Y[None]) ** 2, axis=0)
    phuong_sai = np.maximum(phuong_sai, -phat_trien_toi_thieu / np.log(0.01))
    phuong_sai = np.maximum(phuong_sai, eps)

    cac_hang, cac_cot, cac_gia_tri_tam = [], [], []
    tong_trong_so = np.zeros((h, w))
    cac_muc = []
    for dy in range(-cua_so, cua_so + 1):
        for dx in range(-cua_so, cua_so + 1):
            if dy == 0 and dx == 0:
                continue
            lan_can = dem[cua_so + dy:cua_so + dy + h, cua_so + dx:cua_so + dx + w]
            chi_so_lan_can = chi_so_dem[cua_so + dy:cua_so + dy + h, cua_so + dx:cua_so + dx + w]
            trong_so = np.exp(-((lan_can - Y) ** 2) / (2.0 * phuong_sai))
            hop_le = chi_so_lan_can != chi_so  # bo lang gieng bi "kep" o bien
            trong_so = np.where(hop_le, trong_so, 0.0)
            tong_trong_so += trong_so
            cac_muc.append((chi_so_lan_can, trong_so))

    tong_trong_so = np.maximum(tong_trong_so, 1e-12)
    tu_do = ~mat_na_net_ve
    for chi_so_lan_can, trong_so in cac_muc:
        da_chuan_hoa = trong_so / tong_trong_so
        chon = tu_do & (da_chuan_hoa > 0)
        cac_hang.append(chi_so[chon])
        cac_cot.append(chi_so_lan_can[chon])
        cac_gia_tri_tam.append(-da_chuan_hoa[chon])
    cac_hang.append(chi_so.ravel())
    cac_cot.append(chi_so.ravel())
    cac_gia_tri_tam.append(np.ones(n))
    A = sparse.csr_matrix(
        (np.concatenate(cac_gia_tri_tam), (np.concatenate(cac_hang), np.concatenate(cac_cot))),
        shape=(n, n),
    )
    return A


def to_mau_levin(xam, bgr_net_ve, mat_na_net_ve, cua_so=1):
    """To mau anh xam `gray` (uint8 HxW) tu anh net ve `scribble_bgr` (HxWx3)
    va mat na `scribble_mask` (True tai pixel co net ve). Tra ve anh BGR uint8."""
    xam = np.asarray(xam)
    if xam.ndim == 3:
        raise ValueError("Dau vao phai la anh xam")
    mat_na = np.asarray(mat_na_net_ve, dtype=bool)
    if not np.any(mat_na):
        return np.repeat(xam[:, :, None], 3, axis=2)
    Y = xam.astype(np.float64) / 255.0
    yuv_net_ve = bgr_sang_yuv(bgr_net_ve)
    A = _ma_tran_lien_ket(Y, mat_na, cua_so)
    A = A.tocsc()
    ra = np.zeros(xam.shape + (3,))
    ra[..., 0] = Y
    for kenh in (1, 2):
        b = np.where(mat_na, yuv_net_ve[..., kenh], 0.0).ravel()
        ra[..., kenh] = spsolve(A, b).reshape(xam.shape)
    return yuv_sang_bgr(ra)


# ---------------------------------------------------------------------------
# Net ve (scribble) mo ta bang JSON de tai lap ket qua
# ---------------------------------------------------------------------------
def _ve_dia(khung_ve, mat_na, y, x, ban_kinh, mau):
    h, w = mat_na.shape
    y0, y1 = max(0, y - ban_kinh), min(h, y + ban_kinh + 1)
    x0, x1 = max(0, x - ban_kinh), min(w, x + ban_kinh + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dia = (yy - y) ** 2 + (xx - x) ** 2 <= ban_kinh * ban_kinh
    khung_ve[y0:y1, x0:x1][dia] = mau
    mat_na[y0:y1, x0:x1][dia] = True


def ve_cac_net(hinh_dang, cac_net):
    """Ve cac net (polyline) len canvas. Moi net: {"color": [B,G,R] hoac
    {"rgb": [R,G,B]}, "width": 4, "points": [[x, y], ...]} theo toa do pixel."""
    h, w = hinh_dang[:2]
    khung_ve = np.zeros((h, w, 3), dtype=np.uint8)
    mat_na = np.zeros((h, w), dtype=bool)
    for mang_net in cac_net:
        if "rgb" in mang_net:
            mau = np.array(mang_net["rgb"][::-1], dtype=np.uint8)
        else:
            mau = np.array(mang_net["color"], dtype=np.uint8)
        ban_kinh = max(1, int(mang_net.get("width", 4)) // 2)
        cac_diem = mang_net["points"]
        for (x0, y0), (x1, y1) in zip(cac_diem, cac_diem[1:] or cac_diem):
            so_buoc = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
            for t in np.linspace(0.0, 1.0, so_buoc):
                _ve_dia(khung_ve, mat_na, int(round(y0 + t * (y1 - y0))), int(round(x0 + t * (x1 - x0))), ban_kinh, mau)
    return khung_ve, mat_na


def cac_net_ve_tu_rgba(rgba, hinh_dang, nguong_alpha=128):
    """Chuyen anh net ve RGBA (vd. tu canvas ve tay tren giao dien) thanh cap
    (scribble_bgr, scribble_mask) dung dinh dang to_mau_levin nhan.

    Anh RGBA co the khac kich thuoc anh goc (canvas hien thi thu nho): duoc
    dua ve `shape` bang lay mau lan can gan nhat (giu nguyen mau net, khong
    tron mau o bien). Pixel co alpha >= alpha_threshold la pixel co net.
    """
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("Anh net ve phai co dang (H, W, 4) RGBA")
    h, w = int(hinh_dang[0]), int(hinh_dang[1])
    h_nguon, w_nguon = rgba.shape[:2]
    cac_hang = np.minimum(((np.arange(h) + 0.5) * h_nguon / h).astype(int), h_nguon - 1)
    cac_cot = np.minimum(((np.arange(w) + 0.5) * w_nguon / w).astype(int), w_nguon - 1)
    da_doi_kich_thuoc = rgba[cac_hang[:, None], cac_cot[None, :]]
    mat_na = da_doi_kich_thuoc[:, :, 3].astype(np.int32) >= int(nguong_alpha)
    khung_ve = np.zeros((h, w, 3), dtype=np.uint8)
    khung_ve[mat_na] = da_doi_kich_thuoc[:, :, 2::-1][mat_na].astype(np.uint8)  # RGB -> BGR
    return khung_ve, mat_na


def tai_cac_net(duong_dan, ti_le=1.0):
    with open(duong_dan, "r", encoding="utf-8") as xu_ly:
        du_lieu = json.load(xu_ly)
    cac_net = du_lieu["strokes"] if isinstance(du_lieu, dict) else du_lieu
    if ti_le != 1.0:
        for mang_net in cac_net:
            mang_net["points"] = [[p[0] * ti_le, p[1] * ti_le] for p in mang_net["points"]]
    return cac_net


def cac_net_ve_tu_tham_chieu(bgr_tham_chieu, mat_do=0.01, hat_giong=0, manh=2):
    """Lay mau net ve ngau nhien tu anh mau goc (dung cho thi nghiem dinh luong)."""
    bo_sinh_ngau_nhien = np.random.default_rng(hat_giong)
    h, w = bgr_tham_chieu.shape[:2]
    mat_na = np.zeros((h, w), dtype=bool)
    so_luong = int(h * w * mat_do / ((2 * manh + 1) ** 2))
    ys = bo_sinh_ngau_nhien.integers(0, h, so_luong)
    xs = bo_sinh_ngau_nhien.integers(0, w, so_luong)
    for y, x in zip(ys, xs):
        mat_na[max(0, y - manh):y + manh + 1, max(0, x - manh):x + manh + 1] = True
    khung_ve = np.where(mat_na[:, :, None], bgr_tham_chieu, 0).astype(np.uint8)
    return khung_ve, mat_na
