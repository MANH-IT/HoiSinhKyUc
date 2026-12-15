import unittest

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.loi import ThamSo, Tensor
from nghien_cuu.huan_luyen.cau_hinh import CauHinhMatMat
from nghien_cuu.huan_luyen.ham_mat_mat import (
    mat_mat_l1,
    mat_mat_tai_tao_nhan_biet_mat_na,
    mat_mat_mse,
    chuan_hoa_mat_na,
    mat_mat_tai_tao,
)


def gradient_so(ham_mat_mat, tham_so_don, chi_so, epsilon=1e-3):
    goc = tham_so_don.data.flat[chi_so]
    tham_so_don.data.flat[chi_so] = goc + epsilon
    cong = float(ham_mat_mat().data)
    tham_so_don.data.flat[chi_so] = goc - epsilon
    tru = float(ham_mat_mat().data)
    tham_so_don.data.flat[chi_so] = goc
    return (cong - tru) / (2.0 * epsilon)


class KiemThuGiaTriMatMat(unittest.TestCase):
    def test_l1_va_mse_da_biet_gia_tri(self):
        ket_qua_du_doan = Tensor(np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32))
        muc_tieu = np.array([[[[0.0, 2.0], [6.0, 8.0]]]], dtype=np.float32)
        self.assertAlmostEqual(float(mat_mat_l1(ket_qua_du_doan, muc_tieu).data), 2.0)
        self.assertAlmostEqual(float(mat_mat_mse(ket_qua_du_doan, muc_tieu).data), 6.5)

    def test_ket_hop_tai_tao_dung_ca_hai_trong_so(self):
        ket_qua_du_doan = Tensor(np.array([[[[1.0, 2.0]]]], dtype=np.float32))
        muc_tieu = np.array([[[[0.0, 0.0]]]], dtype=np.float32)
        mat_mat = mat_mat_tai_tao(ket_qua_du_doan, muc_tieu, trong_so_l1=0.5, trong_so_mse=0.25)
        self.assertAlmostEqual(float(mat_mat.data), 0.5 * 1.5 + 0.25 * 2.5)

    def test_khong_hop_le_hinh_dang_va_khong_huu_han_gia_tri_bi_tu_choi(self):
        ket_qua_du_doan = Tensor(np.zeros((1, 3, 4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            mat_mat_l1(ket_qua_du_doan, np.zeros((1, 3, 3, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            mat_mat_mse(ket_qua_du_doan, np.full((1, 3, 4, 4), np.nan, dtype=np.float32))
        with self.assertRaises(TypeError):
            mat_mat_l1(np.zeros((1, 3, 4, 4), dtype=np.float32), ket_qua_du_doan)

    def test_khong_trong_so_bi_tu_choi(self):
        ket_qua_du_doan = Tensor(np.zeros((1, 3, 4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            mat_mat_tai_tao(ket_qua_du_doan, ket_qua_du_doan.data, trong_so_l1=0.0, trong_so_mse=0.0)


class KiemThuGradientMatMat(unittest.TestCase):
    def test_l1_gradient_khop_so(self):
        tham_so_don = ThamSo(np.array([[[[0.4, -0.7]]]], dtype=np.float32))
        muc_tieu = np.array([[[[0.1, 0.2]]]], dtype=np.float32)
        mat_mat = mat_mat_l1(tham_so_don, muc_tieu)
        mat_mat.backward()
        chi_so = 0
        giai_tich = float(tham_so_don.grad.flat[chi_so])
        so = gradient_so(lambda: mat_mat_l1(tham_so_don, muc_tieu), tham_so_don, chi_so)
        self.assertAlmostEqual(giai_tich, so, delta=1e-3)

    def test_mse_gradient_khop_so(self):
        tham_so_don = ThamSo(np.array([[[[0.4, -0.7]]]], dtype=np.float32))
        muc_tieu = np.array([[[[0.1, 0.2]]]], dtype=np.float32)
        mat_mat = mat_mat_mse(tham_so_don, muc_tieu)
        mat_mat.backward()
        chi_so = 1
        giai_tich = float(tham_so_don.grad.flat[chi_so])
        so = gradient_so(lambda: mat_mat_mse(tham_so_don, muc_tieu), tham_so_don, chi_so)
        self.assertAlmostEqual(giai_tich, so, delta=1e-3)

    def test_gradient_la_huu_han_tai_khong_hieu(self):
        ket_qua_du_doan = ThamSo(np.zeros((1, 3, 4, 4), dtype=np.float32))
        mat_mat = mat_mat_mse(ket_qua_du_doan, np.zeros((1, 3, 4, 4), dtype=np.float32))
        mat_mat.backward()
        self.assertTrue(np.isfinite(ket_qua_du_doan.grad).all())
        self.assertTrue(np.all(ket_qua_du_doan.grad == 0.0))


class KiemThuMatMatNhanBietMatNa(unittest.TestCase):
    def setUp(self):
        self.du_lieu_du_doan = np.array(
            [[[[0.2, 0.4, 0.6], [0.8, 1.0, 0.0]]]], dtype=np.float32
        )
        self.muc_tieu = np.array(
            [[[[0.0, 0.4, 0.9], [0.8, 0.5, 0.0]]]], dtype=np.float32
        )
        self.mat_na = np.array([[[[0, 255, 255], [0, 0, 0]]]], dtype=np.uint8)

    def test_mat_na_chuan_hoa_khop_giai_doan2_quy_uoc(self):
        da_chuan_hoa = chuan_hoa_mat_na(self.mat_na, self.du_lieu_du_doan.shape)
        self.assertEqual(da_chuan_hoa.dtype, np.float32)
        np.testing.assert_array_equal(da_chuan_hoa[0, 0], self.mat_na[0, 0] / 255.0)

    def test_co_mat_na_mat_mat_bo_qua_nguyen_ven_vung_khi_beta_khong(self):
        tham_so_don = ThamSo(self.du_lieu_du_doan.copy())
        mat_mat = mat_mat_tai_tao_nhan_biet_mat_na(
            tham_so_don, self.muc_tieu, self.mat_na, trong_so_co_mat_na=1.0, trong_so_khong_mat_na=0.0
        )
        mat_mat.backward()
        self.assertEqual(mat_mat.masked_count, 2)
        self.assertEqual(mat_mat.unmasked_count, 4)
        self.assertTrue(np.all(tham_so_don.grad[0, :, 1, :] == 0.0))
        self.assertEqual(float(tham_so_don.grad[0, 0, 0, 0]), 0.0)
        self.assertTrue(np.any(tham_so_don.grad[0, :, 0, 1:] != 0.0))
        self.assertTrue(np.isfinite(tham_so_don.grad).all())

    def test_khong_mat_na_so_hang_dung_phan_bu(self):
        tham_so_don = ThamSo(self.du_lieu_du_doan.copy())
        mat_mat = mat_mat_tai_tao_nhan_biet_mat_na(
            tham_so_don, self.muc_tieu, self.mat_na, trong_so_co_mat_na=0.0, trong_so_khong_mat_na=1.0
        )
        mat_mat.backward()
        self.assertTrue(np.any(tham_so_don.grad[0, :, 1, :] != 0.0))
        self.assertTrue(np.all(tham_so_don.grad[0, :, 0, 1:] == 0.0))

    def test_tat_ca_khong_va_tat_ca_mot_mat_na_lam_khong_tao_ra_hang_mat_mat(self):
        for gia_tri in (0, 255):
            mat_na = np.full((1, 1, 2, 3), gia_tri, dtype=np.uint8)
            tham_so_don = ThamSo(self.du_lieu_du_doan.copy())
            mat_mat = mat_mat_tai_tao_nhan_biet_mat_na(
                tham_so_don, self.muc_tieu, mat_na, trong_so_co_mat_na=1.0, trong_so_khong_mat_na=1.0
            )
            mat_mat.backward()
            self.assertGreater(float(mat_mat.data), 0.0)
            self.assertTrue(np.any(tham_so_don.grad != 0.0))
            self.assertTrue(np.isfinite(tham_so_don.grad).all())
            if gia_tri == 0:
                self.assertTrue(mat_mat.mask_fallback["masked_empty"])
            else:
                self.assertTrue(mat_mat.mask_fallback["unmasked_empty"])

    def test_mat_na_nhan_biet_gradient_khop_so(self):
        tham_so_don = ThamSo(self.du_lieu_du_doan.copy())
        ham_mat_mat = lambda: mat_mat_tai_tao_nhan_biet_mat_na(
            tham_so_don, self.muc_tieu, self.mat_na, trong_so_co_mat_na=1.3, trong_so_khong_mat_na=0.4
        )
        mat_mat = ham_mat_mat()
        mat_mat.backward()
        giai_tich = float(tham_so_don.grad[0, 0, 0, 1])
        so = gradient_so(ham_mat_mat, tham_so_don, 1)
        self.assertAlmostEqual(giai_tich, so, delta=2e-3)

    def test_rgb_lo_mat_na_la_lan_rong_qua_kenh(self):
        ket_qua_du_doan = ThamSo(np.full((2, 3, 4, 4), 0.25, dtype=np.float32))
        muc_tieu = np.zeros((2, 3, 4, 4), dtype=np.float32)
        mat_na = np.zeros((2, 1, 4, 4), dtype=np.uint8)
        mat_na[:, :, :2, :] = 255
        mat_mat = mat_mat_tai_tao_nhan_biet_mat_na(
            ket_qua_du_doan, muc_tieu, mat_na, trong_so_co_mat_na=1.0, trong_so_khong_mat_na=0.0
        )
        mat_mat.backward()
        self.assertEqual(mat_mat.masked_count, 2 * 3 * 2 * 4)
        self.assertEqual(mat_mat.unmasked_count, 2 * 3 * 2 * 4)
        self.assertTrue(np.isfinite(ket_qua_du_doan.grad).all())
        self.assertTrue(np.all(ket_qua_du_doan.grad[:, :, :2, :] > 0.0))
        self.assertTrue(np.all(ket_qua_du_doan.grad[:, :, 2:, :] == 0.0))

    def test_khong_hop_le_mat_na_bi_tu_choi(self):
        tham_so_don = ThamSo(self.du_lieu_du_doan.copy())
        with self.assertRaises(ValueError):
            mat_mat_tai_tao_nhan_biet_mat_na(
                tham_so_don, self.muc_tieu, np.zeros((1, 1, 2, 2), dtype=np.uint8)
            )
        with self.assertRaises(ValueError):
            chuan_hoa_mat_na(np.full((1, 1, 2, 3), 300, dtype=np.int32), tham_so_don.shape)
        with self.assertRaises(ValueError):
            CauHinhMatMat(trong_so_co_mat_na=0.0, trong_so_khong_mat_na=0.0)


if __name__ == "__main__":
    unittest.main()
