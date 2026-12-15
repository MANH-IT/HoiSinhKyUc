"""So khop ban ma tran thua (csr) cua superres_manual voi cach tinh dang ma tran day cu."""

import numpy as np
import pytest
from scipy import sparse

from src import dip
from src.superres_manual import _keys_kernel, _resample_matrix, bicubic_resize, degrade, ibp_upscale

TOL = 1e-6


# ---- Ban tham chieu: code ma tran day truoc khi chuyen sang csr ----
def _dense_resample_matrix(n_in, n_out, a=-0.75):
    scale = n_in / n_out
    centers = (np.arange(n_out) + 0.5) * scale - 0.5
    base = np.floor(centers).astype(int)
    M = np.zeros((n_out, n_in))
    for k in range(-1, 3):
        idx = base + k
        weight = _keys_kernel(centers - idx, a)
        np.add.at(M, (np.arange(n_out), np.clip(idx, 0, n_in - 1)), weight)
    return M


def _dense_bicubic(src, out_h, out_w, a=-0.75):
    My = _dense_resample_matrix(src.shape[0], out_h, a)
    Mx = _dense_resample_matrix(src.shape[1], out_w, a)
    if src.ndim == 2:
        return My @ src @ Mx.T
    return np.einsum("ij,jkc,lk->ilc", My, src, Mx)


def _dense_degrade(src, scale=2, sigma=1.0):
    size = int(2 * round(3 * sigma) + 1)
    blurred = dip.gaussian_blur_float(src, size=size, sigma=sigma) if sigma > 0 else src
    h, w = (src.shape[0] // scale) * scale, (src.shape[1] // scale) * scale
    blurred = blurred[:h, :w]
    if src.ndim == 2:
        return blurred.reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3))
    return blurred.reshape(h // scale, scale, w // scale, scale, -1).mean(axis=(1, 3))


def _dense_ibp(Y, scale=2, iterations=10, step=1.0, sigma=1.0):
    out_h, out_w = Y.shape[0] * scale, Y.shape[1] * scale
    X = _dense_bicubic(Y, out_h, out_w)
    for _ in range(iterations):
        X = X + step * _dense_bicubic(Y - _dense_degrade(X, scale, sigma), out_h, out_w)
    return X


def _image(shape, seed=0):
    return np.random.default_rng(seed).uniform(0, 255, size=shape)


@pytest.mark.parametrize("n_in,n_out", [(7, 14), (37, 74), (40, 17), (64, 32), (5, 5), (1, 3)])
def test_resample_matrix_is_csr_and_matches_dense(n_in, n_out):
    M = _resample_matrix(n_in, n_out)
    assert sparse.isspmatrix_csr(M)
    assert M.shape == (n_out, n_in)
    assert np.diff(M.indptr).max() <= 4
    assert np.abs(M.toarray() - _dense_resample_matrix(n_in, n_out)).max() < TOL


@pytest.mark.parametrize("shape,out", [((23, 31), (46, 62)), ((23, 31, 3), (46, 62)),
                                       ((40, 36), (17, 25)), ((40, 36, 3), (17, 25))])
def test_bicubic_resize_up_and_down_matches_dense(shape, out):
    src = _image(shape)
    assert np.abs(bicubic_resize(src, *out) - _dense_bicubic(src, *out)).max() < TOL


@pytest.mark.parametrize("shape", [(24, 30), (25, 31), (24, 30, 3)])
def test_degrade_matches_dense(shape):
    src = _image(shape, seed=1)
    assert np.abs(degrade(src, 2, 1.0) - _dense_degrade(src, 2, 1.0)).max() < TOL


def test_ibp_upscale_matches_dense_float():
    Y = _image((21, 27), seed=2)
    assert np.abs(ibp_upscale(Y, 2, 5) - _dense_ibp(Y, 2, 5)).max() < TOL


def test_ibp_upscale_uint8_matches_dense():
    Y = _image((21, 27), seed=3).astype(np.uint8)
    dense = np.clip(np.rint(_dense_ibp(Y.astype(np.float64), 2, 5)), 0, 255).astype(np.uint8)
    assert np.array_equal(ibp_upscale(Y, 2, 5), dense)
