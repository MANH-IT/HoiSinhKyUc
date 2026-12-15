import unittest

import numpy as np

from nghien_cuu.dip.bo_loc import cac_muc_do_lam_mo
from nghien_cuu.dip.lam_net import mat_na_unsharp
from nghien_cuu.dip._chung import tu_cac_muc_do, sang_cac_muc_do_thuc


class KiemThuUnsharp(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(53)

    def test_cuong_do_khong_la_dong_nhat(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(16, 20), dtype=np.uint8)
        ket_qua = mat_na_unsharp(anh, cuong_do=0.0)
        np.testing.assert_array_equal(ket_qua, anh)

    def test_phang_anh_la_khong_doi(self):
        anh = np.full((16, 16), 90, dtype=np.uint8)
        ket_qua = mat_na_unsharp(anh, cuong_do=2.0, sigma=1.2)
        np.testing.assert_array_equal(ket_qua, anh)

    def test_khop_tuong_minh_cong_thuc_khong_co_nguong(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(20, 24), dtype=np.uint8)
        cac_muc_do = sang_cac_muc_do_thuc(anh)
        da_lam_mo = cac_muc_do_lam_mo(cac_muc_do, sigma=1.4)
        ky_vong = tu_cac_muc_do(cac_muc_do + 0.8 * (cac_muc_do - da_lam_mo), anh)
        ket_qua = mat_na_unsharp(anh, cuong_do=0.8, sigma=1.4)
        np.testing.assert_array_equal(ket_qua, ky_vong)

    def test_buoc_nhay_canh_loi_ich_vuot_muc(self):
        anh = np.zeros((32, 48), dtype=np.uint8)
        anh[:, 24:] = 180
        ket_qua = mat_na_unsharp(anh, cuong_do=1.5, sigma=1.2)
        self.assertEqual(int(ket_qua.min()), 0)
        self.assertGreater(int(ket_qua.max()), 180)

    def test_nguong_de_lai_phang_vung_nguyen_ven(self):
        anh = np.full((12, 12), 100, dtype=np.uint8)
        ket_qua = mat_na_unsharp(anh, cuong_do=3.0, nguong=5.0)
        np.testing.assert_array_equal(ket_qua, anh)

    def test_thuc_anh_giu_da_chuan_hoa(self):
        anh = self.bo_sinh_ngau_nhien.random((14, 18), dtype=np.float64)
        ket_qua = mat_na_unsharp(anh, cuong_do=0.7, sigma=1.0)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertTrue(np.all(ket_qua >= 0.0))
        self.assertTrue(np.all(ket_qua <= 1.0))

    def test_mau_hinh_dang_la_duoc_giu(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
        ket_qua = mat_na_unsharp(anh, cuong_do=0.5)
        self.assertEqual(ket_qua.shape, anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_khong_hop_le_dau_vao_nem(self):
        anh = np.zeros((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            mat_na_unsharp(anh, cuong_do=-0.1)
        with self.assertRaises(ValueError):
            mat_na_unsharp(anh, sigma=0.0)
        with self.assertRaises(ValueError):
            mat_na_unsharp(anh, nguong=-1.0)
        with self.assertRaises(ValueError):
            mat_na_unsharp(anh, phan_dem="wrap")
        with self.assertRaises(ValueError):
            mat_na_unsharp(np.full((4, 4), np.nan))


if __name__ == "__main__":
    unittest.main()
