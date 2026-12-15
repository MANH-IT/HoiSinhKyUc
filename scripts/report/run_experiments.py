"""Chay toan bo thi nghiem cho bao cao (nguon so lieu DUY NHAT cua bao cao).

Chay tu thu muc goc repo:
    pip install scikit-image matplotlib      # anh chuan + ve hinh
    python scripts/report/run_experiments.py [--with-tests]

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

REPO = Path(__file__).resolve().parents[2]


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


# Ghi nhan trang thai git TRUOC khi script ghi lai hinh/results.json: savefig
# luon ghi lai file PNG nen kiem tra o cuoi script se luon thay "dirty".
GIT_COMMIT = _git("rev-parse", "--short", "HEAD")
GIT_DIRTY = bool(_git("status", "--porcelain", "--untracked-files=no"))
sys.path.insert(0, str(REPO))
from src import dip
from src.metrics import psnr, ssim
from src.quality import analyze
from src.filters_manual import to_gray, bilateral_filter, unsharp_mask
from src.inpaint_manual import fmm_inpaint, diffusion_inpaint, exemplar_inpaint
from src.defects_manual import detect_defects_manual
from src.inpainting import detect_defects
from src.frequency import remove_periodic_noise, log_spectrum
from src.colorize_manual import levin_colorize, scribbles_from_reference, render_strokes, load_strokes, bgr_to_yuv
from src.superres_manual import bicubic_resize, ibp_upscale, degrade
from src.pipeline_manual import restore_manual, ManualConfig

OUT = REPO / "docs" / "report"; FIG = OUT / "figures"; FIG.mkdir(exist_ok=True, parents=True)
SAMPLE = REPO / "data" / "samples" / "chan_dung_goc.png"
if not SAMPLE.exists():
    # Anh mau: nua trai docs/images/before-after.jpg, thu ve 388x515, chuyen xam BT.601.
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    _both = cv2.imread(str(REPO / "docs" / "images" / "before-after.jpg"))
    _left = cv2.resize(_both[:, :776], (388, 515), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(SAMPLE), to_gray(_left))
TMP = Path(tempfile.mkdtemp(prefix="hsk_report_"))
for seed in (42, 999):
    subprocess.run([sys.executable, str(REPO / "scripts" / "generate_defect_dataset.py"), "--count", "10",
                    "--seed", str(seed), "--output", str(TMP / f"sd{seed}")], check=True, stdout=subprocess.DEVNULL)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 200,
                     "axes.titlesize": 10})
R = {}


def timeit(fn, repeat=3):
    best = 1e9; out = None
    for _ in range(repeat):
        t = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t)
    return out, best * 1000


def show(ax, im, title):
    if im.ndim == 2:
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    ax.set_title(title); ax.axis("off")


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ du lieu
hero = cv2.imread(str(SAMPLE), 0)
tests_gray = {
    "camera": data.camera()[::2, ::2].copy(),
    "coffee": to_gray(cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR))[::1, ::1][:400, :400].copy(),
    "chelsea": to_gray(cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR)),
    "chan_dung": hero,
}
tests_color = {
    "coffee": cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR),
    "chelsea": cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR),
    "rocket": cv2.cvtColor(data.rocket(), cv2.COLOR_RGB2BGR)[::2, ::2].copy(),
}

# ------------------------------------------------------------------ E1 doi chieu tu cai vs OpenCV
g = tests_gray["camera"]
rows = []
def cmp(name, fm, fc):
    a, ta = timeit(fm); b, tb = timeit(fc)
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    rows.append({"ham": name, "max_diff": int(diff.max()), "mae": float(diff.mean()),
                 "psnr_vs_cv": float(psnr(b, a)), "t_manual": ta, "t_cv": tb})
cmp("Lọc Gauss 5×5", lambda: dip.gaussian_filter(g, 5, 1.0), lambda: cv2.GaussianBlur(g, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101))
cmp("Lọc trung vị 5×5", lambda: dip.median_filter(g, 5), lambda: cv2.medianBlur(g, 5))
cmp("Lọc song phương d=9", lambda: bilateral_filter(g, 9, 4, 30), lambda: cv2.bilateralFilter(g, 9, 30, 4))
cmp("Cân bằng histogram", lambda: dip.histogram_equalization(g), lambda: cv2.equalizeHist(g))
cmp("CLAHE clip 2, 8×8", lambda: dip.clahe(g, 2.0, (8, 8)), lambda: cv2.createCLAHE(2.0, (8, 8)).apply(g))
cmp("Giãn nở 5×5", lambda: dip.dilation(g, 5), lambda: cv2.dilate(g, np.ones((5, 5), np.uint8)))
cmp("Black-hat 9×9", lambda: dip.black_hat(g, 9), lambda: cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_REPLICATE))
cmp("Nội suy bicubic ×2", lambda: bicubic_resize(g, 512, 512), lambda: cv2.resize(g, (512, 512), interpolation=cv2.INTER_CUBIC))
R["e1_dip_vs_opencv"] = rows

# ------------------------------------------------------------------ E2 va anh
def make_damage(shape, seed):
    rng = np.random.default_rng(seed); m = np.zeros(shape, np.uint8)
    h, w = shape
    for _ in range(8):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        ang = rng.uniform(0, np.pi); L = rng.integers(w // 4, w // 2)
        x1, y1 = int(x0 + L * np.cos(ang)), int(y0 + L * np.sin(ang))
        cv2.line(m, (x0, y0), (x1, y1), 255, int(rng.integers(1, 4)))
    for _ in range(15):
        cv2.circle(m, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(1, 4)), 255, -1)
    return m

inp_rows = []; inp_vis = None
for i, (name, img) in enumerate(tests_gray.items()):
    m = make_damage(img.shape, 10 + i); sel = m > 0
    rng = np.random.default_rng(i)
    dam = img.copy(); dam[sel] = np.where(rng.random(sel.sum()) > 0.5, 245, 15)
    methods = {
        "Ảnh hỏng": lambda: dam.copy(),
        "Khuếch tán (tự cài)": lambda: diffusion_inpaint(dam, m, 400),
        "FMM Telea (tự cài)": lambda: fmm_inpaint(dam, m, 3),
        "cv2 Telea": lambda: cv2.inpaint(dam, m, 3, cv2.INPAINT_TELEA),
        "cv2 Navier–Stokes": lambda: cv2.inpaint(dam, m, 3, cv2.INPAINT_NS),
    }
    res = {}
    for meth, fn in methods.items():
        out, t = timeit(fn, 1 if "tự cài" in meth else 3)
        res[meth] = out
        inp_rows.append({"anh": name, "pp": meth, "psnr": float(psnr(img, out)), "ssim": float(ssim(img, out)),
                         "rmse_mask": float(np.sqrt(np.mean((img[sel].astype(float) - out[sel]) ** 2))),
                         "t": t, "ty_le_mask": float(sel.mean())})
    if name == "chan_dung":
        inp_vis = (img, dam, m, res)
R["e2_inpaint"] = inp_rows
img, dam, m, res = inp_vis
fig, ax = plt.subplots(1, 5, figsize=(13, 3.6))
show(ax[0], dam, "a) Ảnh có vết hỏng mô phỏng"); show(ax[1], m, "b) Mask vùng hỏng")
show(ax[2], res["Khuếch tán (tự cài)"], "c) Khuếch tán (tự cài)")
show(ax[3], res["FMM Telea (tự cài)"], "d) FMM Telea (tự cài)"); show(ax[4], res["cv2 Telea"], "e) cv2.inpaint Telea")
save(fig, "fig_inpaint.png")

# ------------------------------------------------------------------ E3 phat hien khuyet diem
def det_eval(root, fn):
    man = json.load(open(root + "/manifest.json")); acc = np.zeros(4)
    for e in man:
        im = cv2.imread(root + "/" + e["image"]); gt = cv2.imread(root + "/" + e["mask"], 0) > 0
        d = fn(im) > 0; tp = (d & gt).sum(); fp = (d & ~gt).sum(); fn_ = (~d & gt).sum()
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn_)
        acc += [p, r, 2 * p * r / max(1e-9, p + r), tp / max(1, tp + fp + fn_)]
    return (acc / len(man)).tolist()
det = {}
for label, fn in [("Hiện tại của repo (detect_defects)", lambda im: detect_defects(im, dilate=0)),
                  ("Tự cài (detect_defects_manual)", lambda im: detect_defects_manual(im, dilate=0))]:
    det[label] = {"hieu_chinh": det_eval(str(TMP / "sd42"), fn), "holdout": det_eval(str(TMP / "sd999"), fn)}
R["e3_detect"] = det
im = cv2.imread(str(TMP / "sd999/images/defect_0003.png")); gt = cv2.imread(str(TMP / "sd999/masks/defect_0003_mask.png"), 0) > 0
pr = detect_defects_manual(im, dilate=0) > 0
ov = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()
ov[pr & gt] = [0, 200, 0]; ov[pr & ~gt] = [230, 0, 0]; ov[~pr & gt] = [255, 160, 0]
hero_mask = detect_defects_manual(cv2.imread(str(SAMPLE), 0))
R["e3_hero_false_positive_ratio"] = float((hero_mask > 0).mean())
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
show(ax[0], im, "a) Ảnh tổng hợp"); show(ax[1], (gt * 255).astype(np.uint8), "b) Ground truth")
ax[2].imshow(ov); ax[2].set_title("c) Lục: đúng, đỏ: thừa, cam: sót"); ax[2].axis("off")
show(ax[3], hero_mask, "d) Mask tự động trên ảnh thật")
save(fig, "fig_detect.png")

# ------------------------------------------------------------------ E4 FFT halftone
def halftone(img, period=6.0, amp=0.35):
    h, w = img.shape; yy, xx = np.mgrid[0:h, 0:w]
    a = np.deg2rad(45)
    pat = 0.5 * (np.cos(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / period) +
                 np.cos(2 * np.pi * (-xx * np.sin(a) + yy * np.cos(a)) / period))
    return np.clip(img.astype(float) * (1 + amp * pat), 0, 255).astype(np.uint8)
ht_rows = []; vis = None
for name in ["camera", "coffee", "chelsea", "chan_dung"]:
    img = tests_gray[name]; ht = halftone(img)
    (fft_out, H, peaks), tf = timeit(lambda: remove_periodic_noise(ht), 1)
    cands = {"Ảnh lưới in": ht, "Gauss σ=1,5 (tự cài)": dip.gaussian_filter(ht, 9, 1.5),
             "Trung vị 5×5 (tự cài)": dip.median_filter(ht, 5), "FFT notch (tự cài)": fft_out}
    for meth, out in cands.items():
        ht_rows.append({"anh": name, "pp": meth, "psnr": float(psnr(img, out)), "ssim": float(ssim(img, out)),
                        "so_dinh": len(peaks) if "FFT" in meth else None})
    if name == "chan_dung":
        vis = (ht, log_spectrum(ht), H, fft_out, cands["Gauss σ=1,5 (tự cài)"])
R["e4_halftone"] = ht_rows
ht, spec, H, fo, gb = vis
fig, ax = plt.subplots(1, 5, figsize=(14, 3.6))
show(ax[0], ht, "a) Ảnh có lưới in mô phỏng")
ax[1].imshow(spec, cmap="magma"); ax[1].set_title("b) Phổ log|F(u,v)|"); ax[1].axis("off")
ax[2].imshow(H, cmap="gray"); ax[2].set_title("c) Bộ lọc notch H(u,v)"); ax[2].axis("off")
show(ax[3], fo, "d) Sau lọc FFT notch"); show(ax[4], gb, "e) Lọc Gauss (so sánh)")
save(fig, "fig_fft.png")
_, _, hp = remove_periodic_noise(hero); R["e4_hero_peaks"] = len(hp)

# ------------------------------------------------------------------ E5 to mau
col_rows = []; colvis = {}
for name, ref in tests_color.items():
    gray = to_gray(ref)
    ref_uv = bgr_to_yuv(ref)[..., 1:]
    for dens in (0.005, 0.01, 0.03):
        canvas, smask = scribbles_from_reference(ref, dens, seed=1)
        out, t = timeit(lambda: levin_colorize(gray, canvas, smask), 1)
        out_uv = bgr_to_yuv(out)[..., 1:]
        col_rows.append({"anh": name, "mat_do": dens, "psnr": float(psnr(ref, out)), "ssim": float(ssim(ref, out)),
                         "rmse_uv": float(np.sqrt(np.mean((out_uv - ref_uv) ** 2)) * 255), "t": t,
                         "colorfulness": analyze(out)["colorfulness"], "colorfulness_goc": analyze(ref)["colorfulness"]})
        if dens == 0.01:
            colvis[name] = (gray, canvas, smask, out, ref)
    g3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    col_rows.append({"anh": name, "mat_do": 0.0, "psnr": float(psnr(ref, g3)), "ssim": float(ssim(ref, g3)),
                     "rmse_uv": float(np.sqrt(np.mean(ref_uv ** 2)) * 255), "t": 0, "colorfulness": 0.0,
                     "colorfulness_goc": analyze(ref)["colorfulness"]})
R["e5_colorize"] = col_rows
fig, ax = plt.subplots(2, 4, figsize=(13, 6.2))
for r, name in enumerate(["coffee", "chelsea"]):
    gray, canvas, smask, out, ref = colvis[name]
    sv = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR); sv[smask] = canvas[smask]
    show(ax[r, 0], gray, "a) Ảnh xám đầu vào"); show(ax[r, 1], sv, "b) Điểm gợi ý màu (1%)")
    show(ax[r, 2], out, "c) Kết quả Levin (tự cài)"); show(ax[r, 3], ref, "d) Ảnh màu gốc")
save(fig, "fig_colorize_eval.png")

# ------------------------------------------------------------------ E6 phong to
sr_rows = []; srvis = None
for name, img in tests_gray.items():
    lr = np.clip(np.rint(degrade(img, 2, 1.0)), 0, 255).astype(np.uint8)
    H2, W2 = lr.shape[0] * 2, lr.shape[1] * 2; ref = img[:H2, :W2]
    methods = {
        "Láng giềng gần (cv2)": lambda: cv2.resize(lr, (W2, H2), interpolation=cv2.INTER_NEAREST),
        "Song tuyến (cv2)": lambda: cv2.resize(lr, (W2, H2), interpolation=cv2.INTER_LINEAR),
        "Bicubic (tự cài)": lambda: bicubic_resize(lr, H2, W2),
        "Lanczos-4 (cv2)": lambda: cv2.resize(lr, (W2, H2), interpolation=cv2.INTER_LANCZOS4),
        "IBP 10 vòng (tự cài)": lambda: ibp_upscale(lr, 2, 10),
    }
    outs = {}
    for meth, fn in methods.items():
        out, t = timeit(fn, 1 if "tự cài" in meth else 3); outs[meth] = out
        sr_rows.append({"anh": name, "pp": meth, "psnr": float(psnr(ref, out)), "ssim": float(ssim(ref, out)), "t": t})
    if name == "camera":
        srvis = (ref, outs)
R["e6_sr"] = sr_rows
ref, outs = srvis; cy, cx, s = 60, 180, 120
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
show(ax[0], ref[cy:cy + s, cx:cx + s], "a) Ảnh gốc độ phân giải cao")
show(ax[1], outs["Song tuyến (cv2)"][cy:cy + s, cx:cx + s], "b) Song tuyến")
show(ax[2], outs["Bicubic (tự cài)"][cy:cy + s, cx:cx + s], "c) Bicubic (tự cài)")
show(ax[3], outs["IBP 10 vòng (tự cài)"][cy:cy + s, cx:cx + s], "d) IBP (tự cài)")
save(fig, "fig_sr.png")
# IBP hoi tu
conv = []
lr = np.clip(np.rint(degrade(tests_gray["camera"], 2, 1.0)), 0, 255).astype(np.uint8)
for it in range(0, 21, 2):
    o = ibp_upscale(lr, 2, it); conv.append((it, float(psnr(tests_gray["camera"][:512, :512], o))))
R["e6_ibp_convergence"] = conv
fig, axc = plt.subplots(figsize=(5, 3))
axc.plot([c[0] for c in conv], [c[1] for c in conv], marker="o", color="#534AB7")
axc.set_xlabel("Số vòng lặp IBP"); axc.set_ylabel("PSNR (dB)"); axc.grid(alpha=0.3)
axc.set_title("Hội tụ của IBP (ảnh camera, ×2)")
save(fig, "fig_ibp_conv.png")

# ------------------------------------------------------------------ E7 pipeline tren anh chan dung
cfg = ManualConfig(strokes=load_strokes(str(REPO / "config/strokes_example.json")), auto_inpaint=False)
final, st, tm = restore_manual(hero, cfg)
cv2.imwrite(str(FIG / "chan_dung_ket_qua_no_ai.png"), final)
R["e7_timing_ms"] = tm; R["e7_info"] = st["info"]
sv = cv2.cvtColor(st["enhance"], cv2.COLOR_GRAY2BGR); sv[st["scribble_mask"]] = st["scribbles"][st["scribble_mask"]]
fig, ax = plt.subplots(2, 3, figsize=(11, 9.6))
show(ax[0, 0], hero, "1) Ảnh gốc (xám)"); show(ax[0, 1], st["denoise"], "2) Lọc song phương")
show(ax[0, 2], st["enhance"], "3) CLAHE + gamma"); show(ax[1, 0], sv, "4) Nét gợi ý màu")
show(ax[1, 1], st["colorize"], "5) Tô màu Levin"); show(ax[1, 2], final, "6) IBP ×2 + làm nét")
save(fig, "fig_pipeline_stages.png")
ai = cv2.imread(str(REPO / "docs/images/restored.jpg"))
fig, ax = plt.subplots(1, 3, figsize=(11, 4.9))
show(ax[0], hero, "a) Ảnh gốc"); show(ax[1], final, "b) Hệ thống tự cài (--no-ai)")
show(ax[2], ai, "c) Nhánh AI: GFPGAN + Caffe + Real-ESRGAN")
save(fig, "fig_compare_ai.png")
q = {"goc": analyze(hero), "tu_cai": analyze(final), "ai": analyze(ai)}
R["e7_quality"] = q
# do lech cau truc: SSIM giua anh xam goc (phong to) va ket qua (xam)
up = bicubic_resize(hero, final.shape[0], final.shape[1])
ai_g = to_gray(cv2.resize(ai, (final.shape[1], final.shape[0]), interpolation=cv2.INTER_AREA))
R["e7_structure_ssim"] = {"tu_cai": float(ssim(up, to_gray(final))), "ai": float(ssim(up, ai_g))}
# bilateral vs gauss tren anh that (crop)
crop = hero[130:330, 100:300]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
show(ax[0], crop, "a) Gốc (vùng mặt)"); show(ax[1], dip.gaussian_filter(crop, 9, 2.0), "b) Lọc Gauss σ=2")
show(ax[2], bilateral_filter(crop, 9, 4, 30), "c) Lọc song phương")
save(fig, "fig_bilateral.png")

# ------------------------------------------------------------------ benchmark va anh cua du an
bdir = TMP / "bench_in"; bdir.mkdir(exist_ok=True)
for name, img in tests_gray.items():
    cv2.imwrite(str(bdir / f"{name}.png"), img)
subprocess.run([sys.executable, str(REPO / "scripts" / "benchmark.py"), "--inpaint", "--input", str(bdir), "--max-size", "512",
                "--repeat", "1", "--output", str(TMP / "bench_out")], check=True, cwd=REPO, stdout=subprocess.DEVNULL,
               env={**os.environ, "PYTHONPATH": str(REPO)})
table = []
for line in (TMP / "bench_out" / "inpaint.md").read_text(encoding="utf-8").splitlines():
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) == 6 and cells[0] not in ("Method", "---") and not cells[0].startswith("-"):
        table.append({"method": cells[0], "psnr": float(cells[1]), "ssim": float(cells[2]), "mask_psnr": float(cells[3]),
                      "mask_ssim": float(cells[4]), "time_ms": float(cells[5])})
R["e9_inpaint_benchmark"] = table

# ------------------------------------------------------------------ thong tin tai lap
meta = {"commit": GIT_COMMIT, "dirty": GIT_DIRTY,
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "os": platform.platform(), "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
try:
    import psutil
    meta["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
except ImportError:
    pass
if "--with-tests" in sys.argv:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO, capture_output=True, text=True).stdout
    meta["pytest_summary"] = out.strip().splitlines()[-1] if out.strip() else ""
R["meta"] = meta

json.dump(R, open(OUT / "results.json", "w"), ensure_ascii=False, indent=1, default=float)
print("done")
