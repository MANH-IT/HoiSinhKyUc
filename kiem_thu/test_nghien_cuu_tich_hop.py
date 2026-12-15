import unittest
from pathlib import Path

import numpy as np

from nghien_cuu.dip.song_phuong import loc_song_phuong
from nghien_cuu.dip.mau import rgb_sang_xam
from nghien_cuu.dip.gamma import dung_gamma
from nghien_cuu.dip.nhieu import uoc_luong_nhieu
from nghien_cuu.dip.lam_net import mat_na_unsharp


class KiemThuTichHop(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(67)

    def test_nghien_cuu_mo_dun_lam_khong_phu_thuoc_tren_opencv_hoac_torch(self):
        thu_muc_nguon = Path(__file__).resolve().parents[1] / "nghien_cuu" / "dip"
        cac_nguon = "\n".join(
            duong_dan.read_text(encoding="utf-8")
            for duong_dan in thu_muc_nguon.glob("*.py")
        )
        self.assertNotIn("cv2", cac_nguon)
        self.assertNotIn("torch", cac_nguon)

    def test_co_dien_chuoi_chay_khong_co_huan_luyen_san_trong_so(self):
        mau = self.bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(48, 64, 3),
            dtype=np.uint8,
        )
        xam = rgb_sang_xam(mau)
        da_khu_nhieu = loc_song_phuong(xam, ban_kinh=2)
        da_hieu_chinh = dung_gamma(da_khu_nhieu, gamma=0.9)
        da_lam_net = mat_na_unsharp(da_hieu_chinh, cuong_do=0.6, sigma=1.2)
        nhieu = uoc_luong_nhieu(da_lam_net)

        self.assertEqual(da_lam_net.shape, xam.shape)
        self.assertEqual(da_lam_net.dtype, np.uint8)
        self.assertEqual(xam.dtype, np.uint8)
        self.assertTrue(np.isfinite(nhieu))
        self.assertGreaterEqual(nhieu, 0.0)

    def test_thuc_chuoi_giu_da_chuan_hoa(self):
        mau = self.bo_sinh_ngau_nhien.random((32, 40, 3), dtype=np.float64)
        xam = rgb_sang_xam(mau)
        da_khu_nhieu = loc_song_phuong(xam, ban_kinh=1)
        da_lam_net = mat_na_unsharp(da_khu_nhieu, cuong_do=0.5)
        self.assertEqual(da_lam_net.dtype, np.float64)
        self.assertTrue(np.all(da_lam_net >= 0.0))
        self.assertTrue(np.all(da_lam_net <= 1.0))


if __name__ == "__main__":
    unittest.main()
