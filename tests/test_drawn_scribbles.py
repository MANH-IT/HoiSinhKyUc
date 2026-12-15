import numpy as np
import pytest

from src.colorize_manual import render_strokes, scribbles_from_rgba
from src.pipeline_manual import ManualConfig, restore_manual


def _rgba_with_stroke(h, w):
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[10:14, 5:40] = [200, 162, 138, 255]     # net da (RGB)
    rgba[30:33, 5:40] = [45, 36, 32, 255]        # net toc
    rgba[20, 5:40] = [9, 9, 9, 60]               # vien mo (alpha thap) bi bo
    return rgba


def test_scribbles_from_rgba_same_size_converts_rgb_to_bgr():
    canvas, mask = scribbles_from_rgba(_rgba_with_stroke(48, 64), (48, 64))
    assert canvas.shape == (48, 64, 3) and canvas.dtype == np.uint8
    assert mask.dtype == bool and mask.sum() == 4 * 35 + 3 * 35
    assert canvas[11, 10].tolist() == [138, 162, 200]
    assert canvas[31, 10].tolist() == [32, 36, 45]
    assert not mask[20].any() and not canvas[~mask].any()


def test_scribbles_from_rgba_rescales_to_image_size_nearest():
    canvas, mask = scribbles_from_rgba(_rgba_with_stroke(48, 64), (96, 128, 3))
    assert mask.shape == (96, 128)
    assert mask.sum() == 4 * (4 * 35 + 3 * 35)
    colors = {tuple(c) for c in canvas[mask].tolist()}
    assert colors == {(138, 162, 200), (32, 36, 45)}


def test_scribbles_from_rgba_rejects_non_rgba():
    with pytest.raises(ValueError):
        scribbles_from_rgba(np.zeros((4, 4, 3), np.uint8), (4, 4))


def _photo():
    yy, xx = np.mgrid[0:48, 0:64]
    return np.clip(60 + 2 * xx + yy, 0, 255).astype(np.uint8)


def test_restore_manual_uses_drawn_scribbles_instead_of_config_strokes():
    drawn = scribbles_from_rgba(_rgba_with_stroke(48, 64), (48, 64))
    config = ManualConfig(upscale=1, fft_notch=False, auto_inpaint=False,
                          strokes=[{"rgb": [0, 0, 255], "width": 4, "points": [[5, 5], [40, 5]]}])
    out, stages, _ = restore_manual(_photo(), config, scribbles=drawn)
    assert out.shape == (48, 64, 3)
    assert np.array_equal(stages["scribble_mask"], drawn[1])
    assert np.array_equal(stages["scribbles"], drawn[0])


def test_restore_manual_empty_drawing_falls_back_to_config_strokes():
    empty = (np.zeros((48, 64, 3), np.uint8), np.zeros((48, 64), bool))
    strokes = [{"rgb": [200, 120, 80], "width": 4, "points": [[5, 5], [40, 30]]}]
    _, stages, _ = restore_manual(_photo(), ManualConfig(upscale=1, auto_inpaint=False, strokes=strokes),
                                  scribbles=empty)
    assert np.array_equal(stages["scribble_mask"], render_strokes((48, 64), strokes)[1])


def test_restore_manual_rejects_wrong_scribble_size():
    drawn = scribbles_from_rgba(_rgba_with_stroke(48, 64), (24, 32))
    with pytest.raises(ValueError):
        restore_manual(_photo(), ManualConfig(upscale=1, auto_inpaint=False), scribbles=drawn)
