"""Pipeline phuc che "khong AI" (--no-ai): moi buoc deu dung thuat toan
tu cai dat trong du an.

  1. Chuyen xam BT.601                         (filters_manual.to_gray)
  2. Khu luoi in tuan hoan bang FFT notch      (frequency.remove_periodic_noise)
  3. Khu nhieu bao toan bien: loc song phuong  (filters_manual.bilateral_filter)
  4. Phat hien vet xuoc/bui + va FMM Telea     (inpaint_manual)
  5. Tang tuong phan CLAHE + gamma             (dip.clahe, filters_manual.gamma_correction)
  6. To mau co huong dan Levin 2004            (colorize_manual.levin_colorize)
  7. Phong to IBP + lam net unsharp            (superres_manual, filters_manual)
"""

import time
from dataclasses import dataclass, field

import numpy as np

from src import dip
from src.colorize_manual import levin_colorize, render_strokes
from src.filters_manual import bilateral_filter, gamma_correction, to_gray, unsharp_mask
from src.frequency import remove_periodic_noise
from src.defects_manual import detect_defects_manual
from src.inpaint_manual import fmm_inpaint
from src.superres_manual import ibp_upscale


@dataclass
class ManualConfig:
    fft_notch: bool = True
    fft_k_sigma: float = 5.0
    bilateral_diameter: int = 9
    bilateral_sigma_space: float = 4.0
    bilateral_sigma_color: float = 30.0
    auto_inpaint: bool = True
    defect_kernel: int = 7
    defect_k_sigma: float = 5.0
    inpaint_radius: int = 3
    clahe_clip: float = 1.5
    clahe_grid: tuple = (8, 8)
    gamma: float = 1.05
    strokes: list = field(default_factory=list)
    upscale: int = 2
    ibp_iterations: int = 10
    sharpen_amount: float = 0.4
    sharpen_sigma: float = 1.2
    sharpen_threshold: float = 3.0


def _channels(image, func):
    if image.ndim == 2:
        return func(image)
    return np.stack([func(image[:, :, c]) for c in range(image.shape[2])], axis=2)


def restore_manual(image, config=None, inpaint_mask=None, scribbles=None):
    """Chay pipeline va tra ve (anh_ket_qua, dict cac buoc trung gian, dict thoi gian ms).

    scribbles: tuy chon (scribble_bgr, scribble_mask) cung kich thuoc anh, vd. net
    ve tay tren giao dien (colorize_manual.scribbles_from_rgba); neu co thi dung
    thay cho config.strokes.
    """
    config = config or ManualConfig()
    stages, timing = {}, {}

    def _step(name, func):
        start = time.perf_counter()
        value = func()
        timing[name] = (time.perf_counter() - start) * 1000.0
        stages[name] = value
        return value

    gray = _step("gray", lambda: to_gray(image))
    current = gray
    info = {"fft_peaks": 0, "defect_ratio": 0.0}

    if config.fft_notch:
        def _fft():
            out, _, peaks = remove_periodic_noise(current, k_sigma=config.fft_k_sigma)
            info["fft_peaks"] = len(peaks)
            return out
        current = _step("fft", _fft)

    current = _step("denoise", lambda: bilateral_filter(
        current, config.bilateral_diameter, config.bilateral_sigma_space, config.bilateral_sigma_color))

    if inpaint_mask is not None or config.auto_inpaint:
        mask = inpaint_mask if inpaint_mask is not None else detect_defects_manual(
            current, kernel_size=config.defect_kernel, k_sigma=config.defect_k_sigma)
        stages["defect_mask"] = mask
        info["defect_ratio"] = float(np.count_nonzero(mask) / mask.size)
        current = _step("inpaint", lambda: fmm_inpaint(current, mask, config.inpaint_radius))

    current = _step("enhance", lambda: gamma_correction(
        dip.clahe(current, clip_limit=config.clahe_clip, tile_grid=config.clahe_grid), config.gamma))

    if scribbles is not None and not np.any(scribbles[1]):
        scribbles = None
    if scribbles is not None or config.strokes:
        def _color():
            if scribbles is not None:
                canvas, smask = scribbles
                if smask.shape != current.shape[:2]:
                    raise ValueError("scribbles phai cung kich thuoc anh dau vao")
            else:
                canvas, smask = render_strokes(current.shape, config.strokes)
            stages["scribbles"] = canvas
            stages["scribble_mask"] = smask
            return levin_colorize(current, canvas, smask)
        current = _step("colorize", _color)

    if config.upscale > 1:
        current = _step("upscale", lambda: _channels(
            current, lambda ch: ibp_upscale(ch, config.upscale, config.ibp_iterations)))

    current = _step("sharpen", lambda: unsharp_mask(
        current, config.sharpen_amount, config.sharpen_sigma, config.sharpen_threshold))
    stages["info"] = info
    return current, stages, timing
