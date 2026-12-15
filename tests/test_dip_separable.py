"""convolve_separable va cac bo loc dung no phai trung cach tich chap 2D cu (_filter_float)."""

import numpy as np
import pytest

from src import dip

TOL = 1e-9


def _image(shape, seed=0, dtype=np.float64):
    values = np.random.default_rng(seed).uniform(0, 255, size=shape)
    return values.astype(dtype) if dtype == np.uint8 else values


SHAPES = [(31, 47), (31, 47, 3), (17, 9), (16, 23, 3), (5, 7)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("size,sigma", [(3, 0.8), (5, 1.0), (7, 1.0), (9, 1.5), (15, 4.0)])
def test_gaussian_blur_float_matches_2d(shape, size, sigma):
    image = _image(shape, seed=size)
    old = dip.convolution(image, dip.gaussian_kernel(size, sigma))
    new = dip.gaussian_blur_float(image, size, sigma)
    assert new.shape == image.shape
    assert np.abs(new - old).max() < TOL


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("size,sigma", [(3, 1.0), (5, 1.0), (9, 2.0)])
def test_gaussian_filter_uint8_matches_2d(shape, size, sigma):
    image = _image(shape, seed=1, dtype=np.uint8)
    old = dip._convert_output(dip.convolution(image, dip.gaussian_kernel(size, sigma)), image)
    assert np.array_equal(dip.gaussian_filter(image, size, sigma), old)


@pytest.mark.parametrize("padding", ["reflect", "edge", "constant", "symmetric", "wrap"])
@pytest.mark.parametrize("shape", [(23, 29), (23, 29, 3)])
def test_gaussian_padding_modes_match_2d(padding, shape):
    image = _image(shape, seed=2)
    old = dip.convolution(image, dip.gaussian_kernel(7, 1.3), padding=padding)
    assert np.abs(dip.gaussian_blur_float(image, 7, 1.3, padding=padding) - old).max() < TOL


@pytest.mark.parametrize("kx,ky", [
    ([1.0, -2.0, 0.5], [0.25, 0.5, 0.25]),        # bat doi xung
    ([1.0, 3.0], [2.0, -1.0, 4.0, 0.5]),           # do dai chan
    ([0.2, 0.0, 0.0, 0.0, 0.8], [1.0]),            # mot truc
])
@pytest.mark.parametrize("shape", [(19, 26), (19, 26, 3)])
def test_convolve_separable_general_kernels_match_outer(kx, ky, shape):
    image = _image(shape, seed=3)
    old = dip.convolution(image, np.outer(ky, kx))
    assert np.abs(dip.convolve_separable(image, kx, ky) - old).max() < TOL


def test_convolve_separable_rejects_empty_kernel():
    with pytest.raises(ValueError):
        dip.convolve_separable(np.zeros((4, 4)), [], [1.0])


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("size", [3, 5, 7])
def test_box_blur_matches_2d(shape, size):
    image = _image(shape, seed=4, dtype=np.uint8)
    assert np.array_equal(dip.box_blur(image, size), dip.filter2d(image, dip.box_kernel(size)))


@pytest.mark.parametrize("shape", [(31, 47), (31, 47, 3), (6, 5)])
def test_sobel_matches_2d(shape):
    image = _image(shape, seed=5, dtype=np.uint8)
    gray = dip._as_float(dip._as_gray(image))
    gx, gy = dip.sobel_gradients(image)
    assert np.abs(gx - dip._filter_float(gray, dip._SOBEL_X)).max() < TOL
    assert np.abs(gy - dip._filter_float(gray, dip._SOBEL_Y)).max() < TOL


def test_gaussian_kernel_is_outer_of_1d():
    g = dip.gaussian_kernel_1d(7, 1.0)
    assert np.isclose(g.sum(), 1.0)
    assert np.array_equal(dip.gaussian_kernel(7, 1.0), np.outer(g, g))
