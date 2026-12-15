import unittest

import numpy as np

from nghien_cuu.dip.song_phuong import loc_song_phuong
from nghien_cuu.dip.nhieu import uoc_luong_nhieu


class KiemThuSongPhuong(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(43)

    def test_hang_anh_la_khong_doi(self):
        anh = np.full((16, 20), 77, dtype=np.uint8)
        ket_qua = loc_song_phuong(anh, ban_kinh=2)
        self.assertEqual(ket_qua.dtype, np.uint8)
        np.testing.assert_array_equal(ket_qua, anh)

    def test_xung_la_bi_chan_nhung_khong_hoan_toan_da_loai_bo(self):
        anh = np.full((16, 16), 20, dtype=np.uint8)
        anh[8, 8] = 255
        ket_qua = loc_song_phuong(
            anh,
            ban_kinh=3,
            khong_gian_sigma=1.5,
            khoang_sigma=120.0,
        )
        self.assertEqual(ket_qua.shape, anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)
        self.assertGreater(int(ket_qua[8, 8]), 20)
        self.assertLess(int(ket_qua[8, 8]), 255)

    def test_buoc_nhay_canh_la_duoc_giu_ra_xa_tu_bien(self):
        anh = np.zeros((24, 32), dtype=np.uint8)
        anh[:, 16:] = 200
        ket_qua = loc_song_phuong(anh, ban_kinh=2, khoang_sigma=90.0)
        self.assertEqual(int(ket_qua[5, 3]), 0)
        self.assertEqual(int(ket_qua[5, 28]), 200)
        self.assertGreater(int(ket_qua[5, 15]), 0)
        self.assertLess(int(ket_qua[5, 15]), 200)

    def test_nhieu_la_giam_tren_phang_tong_hop_anh(self):
        sach = np.full((96, 96), 100.0)
        anh_nhieu = sach + self.bo_sinh_ngau_nhien.normal(0.0, 15.0, size=sach.shape)
        anh = np.clip(np.rint(anh_nhieu), 0, 255).astype(np.uint8)
        truoc = uoc_luong_nhieu(anh)
        ket_qua = loc_song_phuong(
            anh,
            ban_kinh=2,
            khong_gian_sigma=1.5,
            khoang_sigma=20.0,
        )
        sau = uoc_luong_nhieu(ket_qua)
        self.assertLess(sau, truoc * 0.75)

    def test_thuc_dau_vao_giu_da_chuan_hoa_khoang(self):
        anh = self.bo_sinh_ngau_nhien.random((20, 24), dtype=np.float64)
        ket_qua = loc_song_phuong(anh, ban_kinh=2)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertEqual(ket_qua.shape, anh.shape)
        self.assertTrue(np.all(ket_qua >= 0.0))
        self.assertTrue(np.all(ket_qua <= 1.0))

    def test_chia_manh_lam_khong_thay_doi_dau_ra(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(30, 36), dtype=np.uint8)
        day_du = loc_song_phuong(anh, ban_kinh=2, manh_hang=64)
        chia_manh = loc_song_phuong(anh, ban_kinh=2, manh_hang=7)
        np.testing.assert_array_equal(day_du, chia_manh)

    def test_khong_hop_le_dau_vao_nem(self):
        anh = np.zeros((8, 8), dtype=np.uint8)
        mau = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            loc_song_phuong(mau)
        with self.assertRaises(ValueError):
            loc_song_phuong(anh, ban_kinh=0)
        with self.assertRaises(ValueError):
            loc_song_phuong(anh, khong_gian_sigma=0.0)
        with self.assertRaises(ValueError):
            loc_song_phuong(anh, khoang_sigma=-1.0)
        with self.assertRaises(ValueError):
            loc_song_phuong(anh, manh_hang=0)
        with self.assertRaises(ValueError):
            loc_song_phuong(np.full((4, 4), np.nan))


if __name__ == "__main__":
    unittest.main()
