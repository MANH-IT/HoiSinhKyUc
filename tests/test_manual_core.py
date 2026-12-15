import cv2
import numpy as np
import pytest

from src.colorize_manual import bgr_to_yuv, levin_colorize, render_strokes, yuv_to_bgr
from src.filters_manual import bilateral_filter, gamma_correction, to_gray, unsharp_mask
from src.frequency import remove_periodic_noise
from src.defects_manual import detect_defects_manual, label_components
from src.inpaint_manual import diffusion_inpaint, fmm_inpaint
from src.metrics import psnr
from src.pipeline_manual import ManualConfig, restore_manual
from src.superres_manual import bicubic_resize, degrade, ibp_upscale


def _scene(h=96, w=128):
    yy, xx = np.mgrid[0:h, 0:w]
    img = 80 + 60 * np.sin(xx / 9.0) + 40 * (yy / h)
    img[30:60, 40:90] += 50
    return np.clip(img, 0, 255).astype(np.uint8)


def test_to_gray_matches_opencv():
    bgr = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    diff = np.abs(to_gray(bgr).astype(int) - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    assert diff.max() <= 1


def test_bilateral_matches_opencv():
    img = _scene()
    diff = np.abs(bilateral_filter(img, 9, 4, 30).astype(int) - cv2.bilateralFilter(img, 9, 30, 4))
    assert diff.max() <= 1


def test_bicubic_matches_opencv():
    img = _scene()
    ours = bicubic_resize(img, 192, 256)
    ref = cv2.resize(img, (256, 192), interpolation=cv2.INTER_CUBIC)
    assert np.abs(ours.astype(int) - ref).max() <= 1


def test_ibp_improves_over_bicubic():
    img = _scene()
    low = np.clip(np.rint(degrade(img, 2, 1.0)), 0, 255).astype(np.uint8)
    assert psnr(img, ibp_upscale(low, 2, 10)) > psnr(img, bicubic_resize(low, 96, 128))


def test_fmm_close_to_opencv_and_empty_mask():
    img = _scene()
    mask = np.zeros_like(img)
    cv2.line(mask, (5, 10), (120, 80), 255, 2)
    damaged = img.copy()
    damaged[mask > 0] = 0
    ours = fmm_inpaint(damaged, mask, 3)
    ref = cv2.inpaint(damaged, mask, 3, cv2.INPAINT_TELEA)
    assert psnr(img, ours) >= psnr(img, ref) - 2.0
    assert psnr(img, diffusion_inpaint(damaged, mask, 300)) > psnr(img, damaged)
    assert np.array_equal(fmm_inpaint(img, np.zeros_like(img)), img)


def test_fmm_rejects_wrong_mask_shape():
    with pytest.raises(ValueError):
        fmm_inpaint(_scene(), np.zeros((10, 10), np.uint8))


def test_label_components_counts():
    mask = np.zeros((20, 20), np.uint8)
    mask[2:5, 2:5] = 1
    mask[10:12, 10:18] = 1
    _, sizes = label_components(mask)
    assert sorted(sizes[1:].tolist()) == [9, 16]


def test_detect_defects_finds_scratch():
    img = np.full((96, 128), 140, np.uint8)
    gt = np.zeros_like(img)
    cv2.line(gt, (10, 20), (110, 70), 255, 1)
    img[gt > 0] = 20
    pred = detect_defects_manual(img, dilate=0) > 0
    assert (pred & (gt > 0)).sum() / (gt > 0).sum() > 0.8


def test_fft_notch_removes_grid():
    img = _scene(128, 128)
    yy, xx = np.mgrid[0:128, 0:128]
    noisy = np.clip(img * (1 + 0.3 * np.cos(2 * np.pi * (xx + yy) / 8.0)), 0, 255).astype(np.uint8)
    out, _, peaks = remove_periodic_noise(noisy)
    assert len(peaks) >= 1 and psnr(img, out) > psnr(img, noisy) + 3


def test_yuv_roundtrip_and_levin_keeps_luma():
    bgr = np.random.default_rng(1).integers(0, 256, (20, 20, 3), dtype=np.uint8)
    assert np.abs(yuv_to_bgr(bgr_to_yuv(bgr)).astype(int) - bgr).max() <= 1
    gray = _scene(48, 64)
    canvas, mask = render_strokes(gray.shape, [{"rgb": [200, 120, 80], "width": 4, "points": [[5, 5], [60, 40]]}])
    out = levin_colorize(gray, canvas, mask)
    assert out.shape == gray.shape + (3,)
    assert np.abs(to_gray(out).astype(int) - gray).mean() < 3.0


def test_gamma_and_unsharp():
    img = _scene()
    assert gamma_correction(img, 1.0).tolist() == img.tolist()
    assert unsharp_mask(img, 0.5, 1.0).std() >= img.std()


def test_pipeline_manual_runs():
    out, stages, timing = restore_manual(_scene(), ManualConfig(upscale=2, ibp_iterations=2))
    assert out.shape == (192, 256)
    assert "denoise" in stages and "sharpen" in timing


def test_fmm_on_synthetic_defect_dataset_matches_opencv():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[1] / "scripts" / "generate_defect_dataset.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    ours, ref = [], []
    for index in range(4):
        image, mask = gen.make_sample(index, 7)
        clean = cv2.GaussianBlur(np.random.default_rng(index).integers(90, 170, image.shape, dtype=np.uint8), (0, 0), 2.0)
        damaged = clean.copy()
        damaged[mask > 0] = image[mask > 0]
        sel = mask > 0
        ours.append(psnr(clean[sel], fmm_inpaint(damaged, mask, 3)[sel]))
        ref.append(psnr(clean[sel], cv2.inpaint(damaged, mask, 3, cv2.INPAINT_TELEA)[sel]))
    assert np.mean(ours) >= np.mean(ref) - 0.5


def test_detect_defects_default_threshold_k5():
    import inspect
    assert inspect.signature(detect_defects_manual).parameters["k_sigma"].default == 5.0
    assert ManualConfig().defect_k_sigma == 5.0
