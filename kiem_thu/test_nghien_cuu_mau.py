import unittest

import numpy as np

from nghien_cuu.dip.mau import (
    bgr_sang_xam,
    xam_sang_rgb,
    rgb_sang_xam,
    rgb_sang_hsv,
)


class KiemThuMau(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(41)

    def test_rgb_sang_xam_tay_da_tinh_gia_tri(self):
        anh = np.array([[[10, 100, 200]]], dtype=np.uint8)
        ket_qua = rgb_sang_xam(anh)
        self.assertEqual(ket_qua.shape, (1, 1))
        self.assertEqual(ket_qua.dtype, np.uint8)
        self.assertEqual(int(ket_qua[0, 0]), 84)

    def test_rgb_sang_xam_thuc_dung_da_chuan_hoa_dau_vao(self):
        anh = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float64)
        ket_qua = rgb_sang_xam(anh)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertAlmostEqual(float(ket_qua[0, 0]), 0.299, places=12)

    def test_bgr_thu_tu_la_tuong_minh_va_khac(self):
        anh = np.array([[[10, 100, 200]]], dtype=np.uint8)
        rgb = int(rgb_sang_xam(anh)[0, 0])
        bgr = int(bgr_sang_xam(anh)[0, 0])
        self.assertEqual(bgr, 120)
        self.assertNotEqual(rgb, bgr)

    def test_xam_sang_rgb_trung_lap_kenh(self):
        anh = np.array([[0, 128, 255]], dtype=np.uint8)
        ket_qua = xam_sang_rgb(anh)
        self.assertEqual(ket_qua.shape, (1, 3, 3))
        self.assertEqual(ket_qua.dtype, np.uint8)
        ky_vong = np.stack((anh, anh, anh), axis=2)
        np.testing.assert_array_equal(ket_qua, ky_vong)

    def test_rgb_sang_hsv_mau_goc_va_khong_mau(self):
        anh = np.array(
            [
                [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                [[0, 0, 0], [128, 128, 128], [255, 255, 255]],
            ],
            dtype=np.uint8,
        )
        ket_qua = rgb_sang_hsv(anh)
        self.assertEqual(ket_qua.shape, (2, 3, 3))
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertAlmostEqual(float(ket_qua[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(ket_qua[0, 1, 0]), 120.0)
        self.assertAlmostEqual(float(ket_qua[0, 2, 0]), 240.0)
        self.assertTrue(np.all(ket_qua[0, :, 1] > 0.999))
        self.assertTrue(np.all(ket_qua[0, :, 2] > 0.999))
        self.assertTrue(np.all(ket_qua[1, :, 1] == 0.0))
        self.assertTrue(np.all(ket_qua[1, :, 0] == 0.0))

    def test_ngau_nhien_rgb_sang_hsv_giu_trong_da_khai_bao_khoang(self):
        anh = self.bo_sinh_ngau_nhien.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
        ket_qua = rgb_sang_hsv(anh)
        self.assertTrue(np.all(ket_qua[:, :, 0] >= 0.0))
        self.assertTrue(np.all(ket_qua[:, :, 0] < 360.0))
        self.assertTrue(np.all(ket_qua[:, :, 1:] >= 0.0))
        self.assertTrue(np.all(ket_qua[:, :, 1:] <= 1.0))

    def test_khong_hop_le_dau_vao_nem(self):
        xam = np.zeros((4, 4), dtype=np.uint8)
        mau = np.zeros((4, 4, 3), dtype=np.uint8)
        cac_kenh_xau = np.zeros((4, 4, 4), dtype=np.uint8)
        thuc_xau = np.full((4, 4, 3), 2.0, dtype=np.float64)
        voi_nan = np.full((4, 4, 3), np.nan, dtype=np.float64)

        with self.assertRaises(ValueError):
            rgb_sang_xam(xam)
        with self.assertRaises(ValueError):
            rgb_sang_xam(cac_kenh_xau)
        with self.assertRaises(ValueError):
            rgb_sang_xam(mau, thu_tu_kenh="bgra")
        with self.assertRaises(ValueError):
            rgb_sang_xam(thuc_xau)
        with self.assertRaises(ValueError):
            rgb_sang_hsv(voi_nan)
        with self.assertRaises(ValueError):
            xam_sang_rgb(mau)
        with self.assertRaises(TypeError):
            rgb_sang_xam(np.zeros((4, 4, 3), dtype=np.int16))


if __name__ == "__main__":
    unittest.main()
