"""Chay toan bo thi nghiem cho bao cao (nguon so lieu DUY NHAT cua bao cao).

Chay tu thu muc goc repo:
    pip install scikit-image matplotlib      # anh chuan + ve hinh
    python kich_ban/bao_cao/chay_cac_thi_nghiem.py [--with-tests]

Ket qua: docs/report/results.json va docs/report/figures/*.png
"""
import json, os, platform, subprocess, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

KHO = Path(__file__).resolve().parents[2]


def _git(*tham_so):
    try:
        return subprocess.run(["git", *tham_so], cwd=KHO, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


# Ghi nhan trang thai git TRUOC khi script ghi lai hinh/results.json: savefig
# luon ghi lai file PNG nen kiem tra o cuoi script se luon thay "dirty".
GIT_COMMIT = _git("rev-parse", "--short", "HEAD")
CHUA_SACH_GIT = bool(_git("status", "--porcelain", "--untracked-files=no"))
sys.path.insert(0, str(KHO))
from ma_nguon import dip
from ma_nguon.cac_chi_so_do import psnr, ssim
from ma_nguon.chat_luong import phan_tich
from ma_nguon.bo_loc_thu_cong import sang_xam, loc_song_phuong, mat_na_unsharp
from ma_nguon.va_anh_thu_cong import va_anh_fmm, va_anh_khuech_tan, va_anh_mau_ghep
from ma_nguon.cac_khuyet_diem_thu_cong import phat_hien_cac_khuyet_diem_thu_cong
from ma_nguon.va_anh import phat_hien_cac_khuyet_diem
from ma_nguon.tan_so import loai_bo_nhieu_tuan_hoan, pho_log
from ma_nguon.to_mau_thu_cong import to_mau_levin, cac_net_ve_tu_tham_chieu, ve_cac_net, tai_cac_net, bgr_sang_yuv
from ma_nguon.sieu_phan_giai_thu_cong import doi_kich_thuoc_bicubic, phong_to_ibp, lam_suy_giam
from ma_nguon.quy_trinh_thu_cong import phuc_che_thu_cong, CauHinhThuCong

THU_MUC_RA = KHO / "docs" / "report"; THU_MUC_HINH = THU_MUC_RA / "figures"; THU_MUC_HINH.mkdir(exist_ok=True, parents=True)
MAU = KHO / "data" / "samples" / "chan_dung_goc.png"
if not MAU.exists():
    # Anh mau: nua trai docs/images/before-after.jpg, thu ve 388x515, chuyen xam BT.601.
    MAU.parent.mkdir(parents=True, exist_ok=True)
    _ca_hai = cv2.imread(str(KHO / "docs" / "images" / "before-after.jpg"))
    _trai = cv2.resize(_ca_hai[:, :776], (388, 515), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(MAU), sang_xam(_trai))
TAM = Path(tempfile.mkdtemp(prefix="hsk_report_"))
for hat_giong in (42, 999):
    subprocess.run([sys.executable, str(KHO / "kich_ban" / "sinh_bo_du_lieu_khuyet_diem.py"), "--count", "10",
                    "--seed", str(hat_giong), "--output", str(TAM / f"sd{hat_giong}")], check=True, stdout=subprocess.DEVNULL)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 200,
                     "axes.titlesize": 10})
KQ = {}


def do_thoi_gian(ham, lap_lai=3):
    tot_nhat = 1e9; ra = None
    for _ in range(lap_lai):
        t = time.perf_counter(); ra = ham(); tot_nhat = min(tot_nhat, time.perf_counter() - t)
    return ra, tot_nhat * 1000


def hien(ax, anh_tam, tieu_de):
    if anh_tam.ndim == 2:
        ax.imshow(anh_tam, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(cv2.cvtColor(anh_tam, cv2.COLOR_BGR2RGB))
    ax.set_title(tieu_de); ax.axis("off")


def luu(hinh, ten):
    hinh.tight_layout(); hinh.savefig(THU_MUC_HINH / ten, bbox_inches="tight"); plt.close(hinh)


# ------------------------------------------------------------------ du lieu
chinh = cv2.imread(str(MAU), 0)
xam_kiem_thu = {
    "camera": data.camera()[::2, ::2].copy(),
    "coffee": sang_xam(cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR))[::1, ::1][:400, :400].copy(),
    "chelsea": sang_xam(cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR)),
    "chan_dung": chinh,
}
mau_kiem_thu = {
    "coffee": cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR),
    "chelsea": cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR),
    "rocket": cv2.cvtColor(data.rocket(), cv2.COLOR_RGB2BGR)[::2, ::2].copy(),
}

# ------------------------------------------------------------------ E1 doi chieu tu cai vs OpenCV
g = xam_kiem_thu["camera"]
cac_hang = []
def so_sanh(ten, fm, fc):
    a, ta = do_thoi_gian(fm); b, tb = do_thoi_gian(fc)
    chenh_lech = np.abs(a.astype(np.int32) - b.astype(np.int32))
    cac_hang.append({"ham": ten, "max_diff": int(chenh_lech.max()), "mae": float(chenh_lech.mean()),
                 "psnr_vs_cv": float(psnr(b, a)), "t_manual": ta, "t_cv": tb})
so_sanh("Lọc Gauss 5×5", lambda: dip.loc_gauss(g, 5, 1.0), lambda: cv2.GaussianBlur(g, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101))
so_sanh("Lọc trung vị 5×5", lambda: dip.loc_trung_vi(g, 5), lambda: cv2.medianBlur(g, 5))
so_sanh("Lọc song phương d=9", lambda: loc_song_phuong(g, 9, 4, 30), lambda: cv2.bilateralFilter(g, 9, 30, 4))
so_sanh("Cân bằng histogram", lambda: dip.can_bang_luoc_do(g), lambda: cv2.equalizeHist(g))
so_sanh("CLAHE clip 2, 8×8", lambda: dip.clahe(g, 2.0, (8, 8)), lambda: cv2.createCLAHE(2.0, (8, 8)).apply(g))
so_sanh("Giãn nở 5×5", lambda: dip.phep_gian_no(g, 5), lambda: cv2.dilate(g, np.ones((5, 5), np.uint8)))
so_sanh("Black-hat 9×9", lambda: dip.mu_den(g, 9), lambda: cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_REPLICATE))
so_sanh("Nội suy bicubic ×2", lambda: doi_kich_thuoc_bicubic(g, 512, 512), lambda: cv2.resize(g, (512, 512), interpolation=cv2.INTER_CUBIC))
KQ["e1_dip_vs_opencv"] = cac_hang

# ------------------------------------------------------------------ E2 va anh
def tao_hu_hai(hinh_dang, hat_giong):
    bo_sinh_ngau_nhien = np.random.default_rng(hat_giong); m = np.zeros(hinh_dang, np.uint8)
    h, w = hinh_dang
    for _ in range(8):
        x0, y0 = int(bo_sinh_ngau_nhien.integers(0, w)), int(bo_sinh_ngau_nhien.integers(0, h))
        goc_xoay = bo_sinh_ngau_nhien.uniform(0, np.pi); L = bo_sinh_ngau_nhien.integers(w // 4, w // 2)
        x1, y1 = int(x0 + L * np.cos(goc_xoay)), int(y0 + L * np.sin(goc_xoay))
        cv2.line(m, (x0, y0), (x1, y1), 255, int(bo_sinh_ngau_nhien.integers(1, 4)))
    for _ in range(15):
        cv2.circle(m, (int(bo_sinh_ngau_nhien.integers(0, w)), int(bo_sinh_ngau_nhien.integers(0, h))), int(bo_sinh_ngau_nhien.integers(1, 4)), 255, -1)
    return m

cac_hang_dau_vao = []; hinh_dau_vao = None
for i, (ten, hinh_anh) in enumerate(xam_kiem_thu.items()):
    m = tao_hu_hai(hinh_anh.shape, 10 + i); chon = m > 0
    bo_sinh_ngau_nhien = np.random.default_rng(i)
    anh_hong = hinh_anh.copy(); anh_hong[chon] = np.where(bo_sinh_ngau_nhien.random(chon.sum()) > 0.5, 245, 15)
    cac_phuong_phap = {
        "Ảnh hỏng": lambda: anh_hong.copy(),
        "Khuếch tán (tự cài)": lambda: va_anh_khuech_tan(anh_hong, m, 400),
        "FMM Telea (tự cài)": lambda: va_anh_fmm(anh_hong, m, 3),
        "cv2 Telea": lambda: cv2.inpaint(anh_hong, m, 3, cv2.INPAINT_TELEA),
        "cv2 Navier–Stokes": lambda: cv2.inpaint(anh_hong, m, 3, cv2.INPAINT_NS),
    }
    ket_qua = {}
    for phuong_phap, ham in cac_phuong_phap.items():
        ra, t = do_thoi_gian(ham, 1 if "tự cài" in phuong_phap else 3)
        ket_qua[phuong_phap] = ra
        cac_hang_dau_vao.append({"anh": ten, "pp": phuong_phap, "psnr": float(psnr(hinh_anh, ra)), "ssim": float(ssim(hinh_anh, ra)),
                         "rmse_mask": float(np.sqrt(np.mean((hinh_anh[chon].astype(float) - ra[chon]) ** 2))),
                         "t": t, "ty_le_mask": float(chon.mean())})
    if ten == "chan_dung":
        hinh_dau_vao = (hinh_anh, anh_hong, m, ket_qua)
KQ["e2_inpaint"] = cac_hang_dau_vao
hinh_anh, anh_hong, m, ket_qua = hinh_dau_vao
hinh, ax = plt.subplots(1, 5, figsize=(13, 3.6))
hien(ax[0], anh_hong, "a) Ảnh có vết hỏng mô phỏng"); hien(ax[1], m, "b) Mask vùng hỏng")
hien(ax[2], ket_qua["Khuếch tán (tự cài)"], "c) Khuếch tán (tự cài)")
hien(ax[3], ket_qua["FMM Telea (tự cài)"], "d) FMM Telea (tự cài)"); hien(ax[4], ket_qua["cv2 Telea"], "e) cv2.inpaint Telea")
luu(hinh, "fig_inpaint.png")

# ------------------------------------------------------------------ E3 phat hien khuyet diem
def danh_gia_phat_hien(thu_muc_goc, ham):
    manifest = json.load(open(thu_muc_goc + "/manifest.json")); tich_luy = np.zeros(4)
    for e in manifest:
        anh_tam = cv2.imread(thu_muc_goc + "/" + e["image"]); chuan = cv2.imread(thu_muc_goc + "/" + e["mask"], 0) > 0
        d = ham(anh_tam) > 0; tp = (d & chuan).sum(); fp = (d & ~chuan).sum(); ham_ = (~d & chuan).sum()
        p = tp / max(1, tp + fp); r = tp / max(1, tp + ham_)
        tich_luy += [p, r, 2 * p * r / max(1e-9, p + r), tp / max(1, tp + fp + ham_)]
    return (tich_luy / len(manifest)).tolist()
phat_hien = {}
for nhan_ten, ham in [("Hiện tại của repo (detect_defects)", lambda anh_tam: phat_hien_cac_khuyet_diem(anh_tam, gian_no=0)),
                  ("Tự cài (detect_defects_manual)", lambda anh_tam: phat_hien_cac_khuyet_diem_thu_cong(anh_tam, gian_no=0))]:
    phat_hien[nhan_ten] = {"hieu_chinh": danh_gia_phat_hien(str(TAM / "sd42"), ham), "holdout": danh_gia_phat_hien(str(TAM / "sd999"), ham)}
KQ["e3_detect"] = phat_hien
anh_tam = cv2.imread(str(TAM / "sd999/images/defect_0003.png")); chuan = cv2.imread(str(TAM / "sd999/masks/defect_0003_mask.png"), 0) > 0
du_doan = phat_hien_cac_khuyet_diem_thu_cong(anh_tam, gian_no=0) > 0
lop_phu = cv2.cvtColor(anh_tam, cv2.COLOR_BGR2RGB).copy()
lop_phu[du_doan & chuan] = [0, 200, 0]; lop_phu[du_doan & ~chuan] = [230, 0, 0]; lop_phu[~du_doan & chuan] = [255, 160, 0]
mat_na_chinh = phat_hien_cac_khuyet_diem_thu_cong(cv2.imread(str(MAU), 0))
KQ["e3_hero_false_positive_ratio"] = float((mat_na_chinh > 0).mean())
hinh, ax = plt.subplots(1, 4, figsize=(12, 3.4))
hien(ax[0], anh_tam, "a) Ảnh tổng hợp"); hien(ax[1], (chuan * 255).astype(np.uint8), "b) Ground truth")
ax[2].imshow(lop_phu); ax[2].set_title("c) Lục: đúng, đỏ: thừa, cam: sót"); ax[2].axis("off")
hien(ax[3], mat_na_chinh, "d) Mask tự động trên ảnh thật")
luu(hinh, "fig_detect.png")

# ------------------------------------------------------------------ E4 FFT halftone
def luoi_in(hinh_anh, chu_ky=6.0, bien_do=0.35):
    h, w = hinh_anh.shape; yy, xx = np.mgrid[0:h, 0:w]
    a = np.deg2rad(45)
    mau_hinh = 0.5 * (np.cos(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / chu_ky) +
                 np.cos(2 * np.pi * (-xx * np.sin(a) + yy * np.cos(a)) / chu_ky))
    return np.clip(hinh_anh.astype(float) * (1 + bien_do * mau_hinh), 0, 255).astype(np.uint8)
cac_hang_luoi_in = []; hinh_minh_hoa = None
for ten in ["camera", "coffee", "chelsea", "chan_dung"]:
    hinh_anh = xam_kiem_thu[ten]; luoi_in_tam = luoi_in(hinh_anh)
    (ra_fft, H, cac_dinh), tf = do_thoi_gian(lambda: loai_bo_nhieu_tuan_hoan(luoi_in_tam), 1)
    ung_vien = {"Ảnh lưới in": luoi_in_tam, "Gauss σ=1,5 (tự cài)": dip.loc_gauss(luoi_in_tam, 9, 1.5),
             "Trung vị 5×5 (tự cài)": dip.loc_trung_vi(luoi_in_tam, 5), "FFT notch (tự cài)": ra_fft}
    for phuong_phap, ra in ung_vien.items():
        cac_hang_luoi_in.append({"anh": ten, "pp": phuong_phap, "psnr": float(psnr(hinh_anh, ra)), "ssim": float(ssim(hinh_anh, ra)),
                        "so_dinh": len(cac_dinh) if "FFT" in phuong_phap else None})
    if ten == "chan_dung":
        hinh_minh_hoa = (luoi_in_tam, pho_log(luoi_in_tam), H, ra_fft, ung_vien["Gauss σ=1,5 (tự cài)"])
KQ["e4_halftone"] = cac_hang_luoi_in
luoi_in_tam, dac_ta, H, ra_fft_tam, lam_mo_gauss = hinh_minh_hoa
hinh, ax = plt.subplots(1, 5, figsize=(14, 3.6))
hien(ax[0], luoi_in_tam, "a) Ảnh có lưới in mô phỏng")
ax[1].imshow(dac_ta, cmap="magma"); ax[1].set_title("b) Phổ log|F(u,v)|"); ax[1].axis("off")
ax[2].imshow(H, cmap="gray"); ax[2].set_title("c) Bộ lọc notch H(u,v)"); ax[2].axis("off")
hien(ax[3], ra_fft_tam, "d) Sau lọc FFT notch"); hien(ax[4], lam_mo_gauss, "e) Lọc Gauss (so sánh)")
luu(hinh, "fig_fft.png")
_, _, dinh = loai_bo_nhieu_tuan_hoan(chinh); KQ["e4_hero_peaks"] = len(dinh)

# ------------------------------------------------------------------ E5 to mau
cac_hang_cot = []; hinh_mau = {}
for ten, tham_chieu in mau_kiem_thu.items():
    xam = sang_xam(tham_chieu)
    uv_tham_chieu = bgr_sang_yuv(tham_chieu)[..., 1:]
    for mat_do in (0.005, 0.01, 0.03):
        khung_ve, mat_na_net = cac_net_ve_tu_tham_chieu(tham_chieu, mat_do, hat_giong=1)
        ra, t = do_thoi_gian(lambda: to_mau_levin(xam, khung_ve, mat_na_net), 1)
        uv_ra = bgr_sang_yuv(ra)[..., 1:]
        cac_hang_cot.append({"anh": ten, "mat_do": mat_do, "psnr": float(psnr(tham_chieu, ra)), "ssim": float(ssim(tham_chieu, ra)),
                         "rmse_uv": float(np.sqrt(np.mean((uv_ra - uv_tham_chieu) ** 2)) * 255), "t": t,
                         "colorfulness": phan_tich(ra)["colorfulness"], "colorfulness_goc": phan_tich(tham_chieu)["colorfulness"]})
        if mat_do == 0.01:
            hinh_mau[ten] = (xam, khung_ve, mat_na_net, ra, tham_chieu)
    g3 = cv2.cvtColor(xam, cv2.COLOR_GRAY2BGR)
    cac_hang_cot.append({"anh": ten, "mat_do": 0.0, "psnr": float(psnr(tham_chieu, g3)), "ssim": float(ssim(tham_chieu, g3)),
                     "rmse_uv": float(np.sqrt(np.mean(uv_tham_chieu ** 2)) * 255), "t": 0, "colorfulness": 0.0,
                     "colorfulness_goc": phan_tich(tham_chieu)["colorfulness"]})
KQ["e5_colorize"] = cac_hang_cot
hinh, ax = plt.subplots(2, 4, figsize=(13, 6.2))
for r, ten in enumerate(["coffee", "chelsea"]):
    xam, khung_ve, mat_na_net, ra, tham_chieu = hinh_mau[ten]
    ham_luu = cv2.cvtColor(xam, cv2.COLOR_GRAY2BGR); ham_luu[mat_na_net] = khung_ve[mat_na_net]
    hien(ax[r, 0], xam, "a) Ảnh xám đầu vào"); hien(ax[r, 1], ham_luu, "b) Điểm gợi ý màu (1%)")
    hien(ax[r, 2], ra, "c) Kết quả Levin (tự cài)"); hien(ax[r, 3], tham_chieu, "d) Ảnh màu gốc")
luu(hinh, "fig_colorize_eval.png")

# ------------------------------------------------------------------ E6 phong to
cac_hang_sr = []; hinh_sr = None
for ten, hinh_anh in xam_kiem_thu.items():
    lr = np.clip(np.rint(lam_suy_giam(hinh_anh, 2, 1.0)), 0, 255).astype(np.uint8)
    H2, W2 = lr.shape[0] * 2, lr.shape[1] * 2; tham_chieu = hinh_anh[:H2, :W2]
    cac_phuong_phap = {
        "Láng giềng gần (cv2)": lambda: cv2.resize(lr, (W2, H2), interpolation=cv2.INTER_NEAREST),
        "Song tuyến (cv2)": lambda: cv2.resize(lr, (W2, H2), interpolation=cv2.INTER_LINEAR),
        "Bicubic (tự cài)": lambda: doi_kich_thuoc_bicubic(lr, H2, W2),
        "Lanczos-4 (cv2)": lambda: cv2.resize(lr, (W2, H2), interpolation=cv2.INTER_LANCZOS4),
        "IBP 10 vòng (tự cài)": lambda: phong_to_ibp(lr, 2, 10),
    }
    dau_ra = {}
    for phuong_phap, ham in cac_phuong_phap.items():
        ra, t = do_thoi_gian(ham, 1 if "tự cài" in phuong_phap else 3); dau_ra[phuong_phap] = ra
        cac_hang_sr.append({"anh": ten, "pp": phuong_phap, "psnr": float(psnr(tham_chieu, ra)), "ssim": float(ssim(tham_chieu, ra)), "t": t})
    if ten == "camera":
        hinh_sr = (tham_chieu, dau_ra)
KQ["e6_sr"] = cac_hang_sr
tham_chieu, dau_ra = hinh_sr; cy, cx, s = 60, 180, 120
hinh, ax = plt.subplots(1, 4, figsize=(12, 3.4))
hien(ax[0], tham_chieu[cy:cy + s, cx:cx + s], "a) Ảnh gốc độ phân giải cao")
hien(ax[1], dau_ra["Song tuyến (cv2)"][cy:cy + s, cx:cx + s], "b) Song tuyến")
hien(ax[2], dau_ra["Bicubic (tự cài)"][cy:cy + s, cx:cx + s], "c) Bicubic (tự cài)")
hien(ax[3], dau_ra["IBP 10 vòng (tự cài)"][cy:cy + s, cx:cx + s], "d) IBP (tự cài)")
luu(hinh, "fig_sr.png")
# IBP hoi tu
tich_chap = []
lr = np.clip(np.rint(lam_suy_giam(xam_kiem_thu["camera"], 2, 1.0)), 0, 255).astype(np.uint8)
for no in range(0, 21, 2):
    o = phong_to_ibp(lr, 2, no); tich_chap.append((no, float(psnr(xam_kiem_thu["camera"][:512, :512], o))))
KQ["e6_ibp_convergence"] = tich_chap
hinh, axc = plt.subplots(figsize=(5, 3))
axc.plot([c[0] for c in tich_chap], [c[1] for c in tich_chap], marker="o", color="#534AB7")
axc.set_xlabel("Số vòng lặp IBP"); axc.set_ylabel("PSNR (dB)"); axc.grid(alpha=0.3)
axc.set_title("Hội tụ của IBP (ảnh camera, ×2)")
luu(hinh, "fig_ibp_conv.png")

# ------------------------------------------------------------------ E7 pipeline tren anh chan dung
cau_hinh = CauHinhThuCong(cac_net=tai_cac_net(str(KHO / "cau_hinh/net_vi_du.json")), va_anh_tu_dong=False)
cuoi, st, thoi_gian = phuc_che_thu_cong(chinh, cau_hinh)
cv2.imwrite(str(THU_MUC_HINH / "chan_dung_ket_qua_no_ai.png"), cuoi)
KQ["e7_timing_ms"] = thoi_gian; KQ["e7_info"] = st["info"]
ham_luu = cv2.cvtColor(st["enhance"], cv2.COLOR_GRAY2BGR); ham_luu[st["scribble_mask"]] = st["scribbles"][st["scribble_mask"]]
hinh, ax = plt.subplots(2, 3, figsize=(11, 9.6))
hien(ax[0, 0], chinh, "1) Ảnh gốc (xám)"); hien(ax[0, 1], st["denoise"], "2) Lọc song phương")
hien(ax[0, 2], st["enhance"], "3) CLAHE + gamma"); hien(ax[1, 0], ham_luu, "4) Nét gợi ý màu")
hien(ax[1, 1], st["colorize"], "5) Tô màu Levin"); hien(ax[1, 2], cuoi, "6) IBP ×2 + làm nét")
luu(hinh, "fig_pipeline_stages.png")
ai = cv2.imread(str(KHO / "docs/images/restored.jpg"))
hinh, ax = plt.subplots(1, 3, figsize=(11, 4.9))
hien(ax[0], chinh, "a) Ảnh gốc"); hien(ax[1], cuoi, "b) Hệ thống tự cài (--no-ai)")
hien(ax[2], ai, "c) Nhánh AI: GFPGAN + Caffe + Real-ESRGAN")
luu(hinh, "fig_compare_ai.png")
q = {"goc": phan_tich(chinh), "tu_cai": phan_tich(cuoi), "ai": phan_tich(ai)}
KQ["e7_quality"] = q
# do lech cau truc: SSIM giua anh xam goc (phong to) va ket qua (xam)
phong_len = doi_kich_thuoc_bicubic(chinh, cuoi.shape[0], cuoi.shape[1])
ai_g = sang_xam(cv2.resize(ai, (cuoi.shape[1], cuoi.shape[0]), interpolation=cv2.INTER_AREA))
KQ["e7_structure_ssim"] = {"tu_cai": float(ssim(phong_len, sang_xam(cuoi))), "ai": float(ssim(phong_len, ai_g))}
# bilateral vs gauss tren anh that (crop)
cat = chinh[130:330, 100:300]
hinh, ax = plt.subplots(1, 3, figsize=(10, 3.6))
hien(ax[0], cat, "a) Gốc (vùng mặt)"); hien(ax[1], dip.loc_gauss(cat, 9, 2.0), "b) Lọc Gauss σ=2")
hien(ax[2], loc_song_phuong(cat, 9, 4, 30), "c) Lọc song phương")
luu(hinh, "fig_bilateral.png")

# ------------------------------------------------------------------ benchmark va anh cua du an
thu_muc_do = TAM / "bench_in"; thu_muc_do.mkdir(exist_ok=True)
for ten, hinh_anh in xam_kiem_thu.items():
    cv2.imwrite(str(thu_muc_do / f"{ten}.png"), hinh_anh)
subprocess.run([sys.executable, str(KHO / "kich_ban" / "danh_gia.py"), "--inpaint", "--input", str(thu_muc_do), "--max-size", "512",
                "--repeat", "1", "--output", str(TAM / "bench_out")], check=True, cwd=KHO, stdout=subprocess.DEVNULL,
               env={**os.environ, "PYTHONPATH": str(KHO)})
bang = []
for dong in (TAM / "bench_out" / "inpaint.md").read_text(encoding="utf-8").splitlines():
    cac_o = [c.strip() for c in dong.strip().strip("|").split("|")]
    if len(cac_o) == 6 and cac_o[0] not in ("Method", "---") and not cac_o[0].startswith("-"):
        bang.append({"method": cac_o[0], "psnr": float(cac_o[1]), "ssim": float(cac_o[2]), "mask_psnr": float(cac_o[3]),
                      "mask_ssim": float(cac_o[4]), "time_ms": float(cac_o[5])})
KQ["e9_inpaint_benchmark"] = bang

# ------------------------------------------------------------------ thong tin tai lap
meta = {"commit": GIT_COMMIT, "dirty": CHUA_SACH_GIT,
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "os": platform.platform(), "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
try:
    import psutil
    meta["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
except ImportError:
    pass
if "--with-tests" in sys.argv:
    ra = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=KHO, capture_output=True, text=True).stdout
    meta["pytest_summary"] = ra.strip().splitlines()[-1] if ra.strip() else ""
KQ["meta"] = meta

json.dump(KQ, open(THU_MUC_RA / "results.json", "w"), ensure_ascii=False, indent=1, default=float)
print("done")
