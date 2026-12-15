import unittest

import numpy as np

from nghien_cuu.dip.nhieu import uoc_luong_nhieu, uoc_luong_mad_nhieu


class KiemThuNhieu(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(59)

    def test_phang_gauss_nhieu_la_uoc_luong_trong_dung_sai(self):
        co_so = np.full((128, 128), 110.0)
        anh_nhieu = co_so + self.bo_sinh_ngau_nhien.normal(0.0, 12.0, size=co_so.shape)
        anh = np.clip(np.rint(anh_nhieu), 0, 255).astype(np.uint8)
        uoc_luong = uoc_luong_nhieu(anh)
        self.assertGreater(uoc_luong, 12.0 * 0.75)
        self.assertLess(uoc_luong, 12.0 * 1.25)

    def test_thuc_nhieu_dung_da_chuan_hoa_don_vi(self):
        cac_muc_do_sigma = 18.0
        co_so = np.full((96, 96), 0.4)
        anh_nhieu = co_so + self.bo_sinh_ngau_nhien.normal(
            0.0,
            cac_muc_do_sigma / 255.0,
            size=co_so.shape,
        )
        anh = np.clip(anh_nhieu, 0.0, 1.0)
        uoc_luong = uoc_luong_nhieu(anh)
        ky_vong = cac_muc_do_sigma / 255.0
        self.assertGreater(uoc_luong, ky_vong * 0.7)
        self.assertLess(uoc_luong, ky_vong * 1.3)

    def test_sach_phang_anh_la_gan_khong(self):
        anh = np.full((64, 64), 128, dtype=np.uint8)
        uoc_luong = uoc_luong_mad_nhieu(anh)
        self.assertLess(uoc_luong, 0.5)

    def test_co_cau_truc_canh_nem_uoc_luong_nhung_giu_huu_han(self):
        phang = np.full((64, 64), 100, dtype=np.uint8)
        da_buoc = phang.copy()
        da_buoc[:, 32:] = 190
        uoc_luong_phang = uoc_luong_nhieu(phang)
        uoc_luong_buoc_nhay = uoc_luong_nhieu(da_buoc)
        self.assertTrue(np.isfinite(uoc_luong_buoc_nhay))
        self.assertGreaterEqual(uoc_luong_buoc_nhay, uoc_luong_phang)

    def test_mau_anh_tra_ve_don_gia_tri(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(48, 56, 3), dtype=np.uint8)
        uoc_luong = uoc_luong_nhieu(anh)
        self.assertIsInstance(uoc_luong, float)
        self.assertGreaterEqual(uoc_luong, 0.0)

    def test_khong_hop_le_dau_vao_nem(self):
        anh = np.zeros((8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            uoc_luong_nhieu(anh, sigma=0.0)
        with self.assertRaises(ValueError):
            uoc_luong_nhieu(anh, ban_kinh=0)
        with self.assertRaises(ValueError):
            uoc_luong_nhieu(anh, phan_dem="wrap")
        with self.assertRaises(ValueError):
            uoc_luong_nhieu(np.full((4, 4), np.nan))


if __name__ == "__main__":
    unittest.main()
