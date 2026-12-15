import unittest

import numpy as np

from nghien_cuu.huan_luyen.bo_lay_mau_manh import (
    BoLayMauManh,
    LoiBoLayMauManh,
    gom_cac_manh,
    sang_nchw,
)


class KiemThuChuyenDoi(unittest.TestCase):
    def test_uint8_va_thuc_anh_tro_thanh_1chw_thuc32(self):
        anh = np.arange(12, dtype=np.uint8).reshape(2, 6)
        ket_qua = sang_nchw(anh)
        self.assertEqual(ket_qua.shape, (1, 1, 2, 6))
        self.assertEqual(ket_qua.dtype, np.float32)
        self.assertAlmostEqual(float(ket_qua[0, 0, 1, 5]), 11.0 / 255.0)

        rgb = np.zeros((2, 2, 3), np.float32)
        rgb[:, :, 0] = 0.5
        da_chuyen = sang_nchw(rgb)
        self.assertEqual(da_chuyen.shape, (1, 3, 2, 2))
        self.assertAlmostEqual(float(da_chuyen[0, 0, 0, 0]), 0.5)

    def test_khong_hop_le_anh_bi_tu_choi(self):
        with self.assertRaises(LoiBoLayMauManh):
            sang_nchw(np.zeros((2, 2, 4), np.float32))
        with self.assertRaises(LoiBoLayMauManh):
            sang_nchw(np.full((2, 2, 3), np.nan, np.float32))
        with self.assertRaises(LoiBoLayMauManh):
            sang_nchw(np.full((2, 2, 3), -0.1, np.float32))
        with self.assertRaises(LoiBoLayMauManh):
            sang_nchw(np.full((2, 2, 3), 300, np.int32))

    def test_gom_yeu_cau_khop_hinh_dang(self):
        dau_tien = np.zeros((1, 3, 4, 4), np.float32)
        thu_hai = np.ones((1, 3, 4, 4), np.float32)
        lo = gom_cac_manh((dau_tien, thu_hai))
        self.assertEqual(lo.shape, (2, 3, 4, 4))
        with self.assertRaises(LoiBoLayMauManh):
            gom_cac_manh((dau_tien, np.zeros((1, 3, 3, 4), np.float32)))
        with self.assertRaises(LoiBoLayMauManh):
            gom_cac_manh(())


class KiemThuBoLayMauManh(unittest.TestCase):
    def setUp(self):
        self.chat_luong_thap = np.zeros((10, 12, 3), np.uint8)
        self.chat_luong_thap[:, :, 0] = np.arange(12, dtype=np.uint8)[None, :]
        self.chuan = self.chat_luong_thap.copy()
        self.mat_na = np.zeros((10, 12), np.uint8)
        self.mat_na[2:6, 4:8] = 255
        self.bo_lay_mau = BoLayMauManh(kich_thuoc_manh=4)

    def test_co_dinh_toa_do_la_can_giua_va_on_dinh(self):
        self.assertEqual(self.bo_lay_mau.toa_do(10, 12, co_dinh=True), (3, 4))
        self.assertEqual(self.bo_lay_mau.toa_do(9, 11, co_dinh=True), (2, 3))

    def test_ngau_nhien_toa_do_la_tai_lap_voi_giong_hat_giong(self):
        dau_tien = [self.bo_lay_mau.toa_do(10, 12, np.random.default_rng(7)) for _ in range(3)]
        thu_hai = [self.bo_lay_mau.toa_do(10, 12, np.random.default_rng(7)) for _ in range(3)]
        self.assertEqual(dau_tien, thu_hai)

    def test_khong_hop_le_hinh_hoc_bi_tu_choi(self):
        with self.assertRaises(LoiBoLayMauManh):
            BoLayMauManh(kich_thuoc_manh=0)
        with self.assertRaises(LoiBoLayMauManh):
            self.bo_lay_mau.toa_do(3, 12, co_dinh=True)
        with self.assertRaises(LoiBoLayMauManh):
            self.bo_lay_mau.toa_do(10, 12)

    def test_bo_ba_la_can_chinh_va_mat_na_da_chuan_hoa(self):
        chat_luong_thap, chuan, mat_na = self.bo_lay_mau.sample(self.chat_luong_thap, self.chuan, self.mat_na, co_dinh=True)
        self.assertEqual(chat_luong_thap.shape, (1, 3, 4, 4))
        self.assertEqual(chuan.shape, chat_luong_thap.shape)
        self.assertEqual(mat_na.shape, (1, 1, 4, 4))
        np.testing.assert_array_equal(chat_luong_thap, chuan)
        self.assertAlmostEqual(float(chat_luong_thap[0, 0, 0, 0]), float(self.chat_luong_thap[3, 4, 0]) / 255.0, delta=1e-7)
        mat_na_ky_vong = self.mat_na[3:7, 4:8] / 255.0
        np.testing.assert_array_equal(mat_na[0, 0], mat_na_ky_vong)

    def test_thieu_mat_na_tro_thanh_khong_manh(self):
        _, _, mat_na = self.bo_lay_mau.sample(self.chat_luong_thap, self.chuan, None, co_dinh=True)
        self.assertTrue(np.all(mat_na == 0.0))

    def test_lech_dau_vao_bi_tu_choi(self):
        with self.assertRaises(LoiBoLayMauManh):
            self.bo_lay_mau.sample(self.chat_luong_thap, self.chuan[:8], self.mat_na, co_dinh=True)
        with self.assertRaises(LoiBoLayMauManh):
            self.bo_lay_mau.sample(self.chat_luong_thap, self.chuan, self.mat_na[:8], co_dinh=True)
        with self.assertRaises(LoiBoLayMauManh):
            self.bo_lay_mau.sample(self.chat_luong_thap, self.chuan, np.zeros((10, 12, 3), np.uint8), co_dinh=True)


if __name__ == "__main__":
    unittest.main()
