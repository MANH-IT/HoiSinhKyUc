import unittest

import numpy as np

from nghien_cuu.dip.gamma import dung_gamma


class KiemThuGamma(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(47)

    def test_gamma_mot_la_dong_nhat_nhung_ban_sao_dau_vao(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(12, 16), dtype=np.uint8)
        ket_qua = dung_gamma(anh, gamma=1.0)
        np.testing.assert_array_equal(ket_qua, anh)
        self.assertIsNot(ket_qua, anh)

    def test_forward_gamma_khop_dinh_nghia(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(24, 32), dtype=np.uint8)
        gamma = 1.7
        ket_qua = dung_gamma(anh, gamma=gamma)
        ky_vong = np.clip(
            np.rint((anh.astype(np.float64) / 255.0) ** gamma * 255.0),
            0,
            255,
        ).astype(np.uint8)
        np.testing.assert_array_equal(ket_qua, ky_vong)

    def test_gamma_huong_la_tuong_minh(self):
        anh = np.array([[64, 128, 192]], dtype=np.uint8)
        toi = dung_gamma(anh, gamma=2.0)
        sang = dung_gamma(anh, gamma=0.5)
        self.assertTrue(np.all(toi <= anh))
        self.assertTrue(np.all(sang >= anh))
        self.assertLess(int(toi[0, 1]), 128)
        self.assertGreater(int(sang[0, 1]), 128)

    def test_thuc_dau_vao_tra_ve_da_chuan_hoa_thuc(self):
        anh = np.array([[0.0, 0.25, 1.0]], dtype=np.float64)
        ket_qua = dung_gamma(anh, gamma=2.0)
        self.assertEqual(ket_qua.dtype, np.float64)
        np.testing.assert_allclose(ket_qua, [[0.0, 0.0625, 1.0]], atol=1e-12)

    def test_mau_anh_va_khong_tai_cho(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(10, 12, 3), dtype=np.uint8)
        goc = anh.copy()
        ket_qua = dung_gamma(anh, gamma=0.8)
        np.testing.assert_array_equal(anh, goc)
        self.assertEqual(ket_qua.shape, anh.shape)
        self.assertTrue(np.all(ket_qua <= 255))

    def test_dau_ra_kieu_du_lieu_ghi_de(self):
        anh = np.array([[128]], dtype=np.uint8)
        ket_qua = dung_gamma(anh, gamma=1.0, kieu_du_lieu_dau_ra=np.float32)
        self.assertEqual(ket_qua.dtype, np.float32)
        self.assertAlmostEqual(float(ket_qua[0, 0]), 128.0 / 255.0, places=6)

    def test_khong_hop_le_dau_vao_nem(self):
        anh = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            dung_gamma(anh, gamma=0.0)
        with self.assertRaises(ValueError):
            dung_gamma(anh, gamma=-1.0)
        with self.assertRaises(ValueError):
            dung_gamma(np.full((4, 4), -0.1))
        with self.assertRaises(ValueError):
            dung_gamma(np.full((4, 4), np.nan))
        with self.assertRaises(ValueError):
            dung_gamma(anh, kieu_du_lieu_dau_ra=np.int16)


if __name__ == "__main__":
    unittest.main()
