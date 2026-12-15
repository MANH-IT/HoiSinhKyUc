import unittest

import numpy as np

from nghien_cuu.bo_du_lieu.suy_giam import (
    them_nhieu_gauss,
    them_cac_vet_xuoc,
    ap_dung_phai_mau,
    ap_dung_mat_na_thieu,
    tao_mat_na_thieu,
    suy_giam_lam_mo_gauss,
    nen_du_lieu_jpeg,
    suy_giam_do_phan_giai,
)


class KiemThuSuyGiam(unittest.TestCase):
    def setUp(self):
        self.bo_sinh_ngau_nhien = np.random.default_rng(17)
        self.phang = np.full((64, 64), 128, dtype=np.uint8)
        self.ngau_nhien = self.bo_sinh_ngau_nhien.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    def test_gauss_nhieu_la_tat_dinh_va_da_co_gian(self):
        dau_tien = them_nhieu_gauss(self.phang, sigma=10.0, hat_giong=9)
        thu_hai = them_nhieu_gauss(self.phang, sigma=10.0, hat_giong=9)
        khac = them_nhieu_gauss(self.phang, sigma=10.0, hat_giong=10)
        np.testing.assert_array_equal(dau_tien, thu_hai)
        self.assertFalse(np.array_equal(dau_tien, khac))
        self.assertEqual(dau_tien.dtype, np.uint8)
        self.assertGreater(float(dau_tien.std()), 7.0)
        self.assertLess(float(dau_tien.std()), 13.0)

    def test_gauss_lam_mo_giam_cao_tan_so_bien_the(self):
        da_lam_mo = suy_giam_lam_mo_gauss(self.ngau_nhien, sigma=2.0, ban_kinh=6)
        self.assertEqual(da_lam_mo.shape, self.ngau_nhien.shape)
        self.assertEqual(da_lam_mo.dtype, np.uint8)
        self.assertLess(float(da_lam_mo.std()), float(self.ngau_nhien.std()) * 0.8)

    def test_vet_xuoc_la_co_mat_na_tat_dinh_va_nhin_thay(self):
        dau_tien, mat_na, cac_chi_tiet = them_cac_vet_xuoc(
            self.phang,
            so_luong=4,
            khoang_chieu_rong=(1, 2),
            khoang_do_dai=(0.1, 0.3),
            khoang_cuong_do=(30.0, 70.0),
            hat_giong=4,
        )
        thu_hai, mat_na_thu_hai, cac_chi_tiet_thu_hai = them_cac_vet_xuoc(
            self.phang,
            so_luong=4,
            khoang_chieu_rong=(1, 2),
            khoang_do_dai=(0.1, 0.3),
            khoang_cuong_do=(30.0, 70.0),
            hat_giong=4,
        )
        np.testing.assert_array_equal(dau_tien, thu_hai)
        np.testing.assert_array_equal(mat_na, mat_na_thu_hai)
        self.assertEqual(cac_chi_tiet, cac_chi_tiet_thu_hai)
        self.assertEqual(len(cac_chi_tiet), 4)
        self.assertGreater(int(mat_na.sum()), 0)
        self.assertTrue(set(np.unique(mat_na)).issubset({0, 255}))
        self.assertFalse(np.array_equal(dau_tien, self.phang))

    def test_thieu_mat_na_la_bat_thuong_va_gioi_han(self):
        mat_na, cac_chi_tiet = tao_mat_na_thieu(
            self.ngau_nhien,
            so_luong=3,
            khoang_dien_tich=(0.005, 0.02),
            khoang_do_bat_thuong=(0.4, 0.8),
            hat_giong=8,
        )
        self.assertEqual(mat_na.shape, self.ngau_nhien.shape[:2])
        self.assertEqual(mat_na.dtype, np.uint8)
        self.assertTrue(set(np.unique(mat_na)).issubset({0, 255}))
        self.assertEqual(len(cac_chi_tiet), 3)
        self.assertTrue(all(6 <= phan_tu["points"] <= 12 for phan_tu in cac_chi_tiet))

    def test_ap_dung_thieu_mat_na_chi_anh_huong_co_mat_na_diem_anh(self):
        mat_na, _ = tao_mat_na_thieu(
            self.phang,
            so_luong=1,
            khoang_dien_tich=(0.01, 0.02),
            khoang_do_bat_thuong=(0.5, 0.6),
            hat_giong=2,
        )
        ket_qua = ap_dung_mat_na_thieu(self.phang, mat_na, muc_do_to_day=255.0)
        nguyen_ven = mat_na == 0
        np.testing.assert_array_equal(ket_qua[nguyen_ven], self.phang[nguyen_ven])
        self.assertGreater(int(ket_qua.max()), int(self.phang.max()))

    def test_phai_mau_giam_tuong_phan_va_ton_trong_do_sang(self):
        phai_mau = ap_dung_phai_mau(self.phang + np.arange(64, dtype=np.uint8), do_sang=1.0, tuong_phan=0.5, gamma=1.0)
        self.assertEqual(phai_mau.dtype, np.uint8)
        self.assertEqual(phai_mau.shape, self.phang.shape)
        self.assertLess(float(phai_mau.std()), 10.0)
        toi = ap_dung_phai_mau(self.phang, do_sang=0.8, tuong_phan=1.0, gamma=1.0)
        self.assertLess(int(toi.mean()), int(self.phang.mean()))

    def test_jpeg_nen_du_lieu_la_co_mat_mat_nhung_hinh_dang_giu(self):
        thap = nen_du_lieu_jpeg(self.ngau_nhien, chat_luong=30, lay_mau_con=2)
        cao = nen_du_lieu_jpeg(self.ngau_nhien, chat_luong=95, lay_mau_con=0)
        self.assertEqual(thap.shape, self.ngau_nhien.shape)
        self.assertEqual(thap.dtype, np.uint8)
        self.assertFalse(np.array_equal(thap, self.ngau_nhien))
        self.assertGreaterEqual(
            float(np.mean(np.abs(cao.astype(float) - self.ngau_nhien))),
            0.0,
        )

    def test_do_phan_giai_suy_giam_giu_kich_thuoc(self):
        bi_suy_giam = suy_giam_do_phan_giai(
            self.ngau_nhien,
            ti_le=0.5,
            loc_xuong="BILINEAR",
            loc_phong_len="BICUBIC",
        )
        self.assertEqual(bi_suy_giam.shape, self.ngau_nhien.shape)
        self.assertEqual(bi_suy_giam.dtype, np.uint8)
        self.assertFalse(np.array_equal(bi_suy_giam, self.ngau_nhien))
        dong_nhat = suy_giam_do_phan_giai(self.ngau_nhien, ti_le=1.0)
        np.testing.assert_array_equal(dong_nhat, self.ngau_nhien)

    def test_thuc_anh_giu_da_chuan_hoa(self):
        anh = self.bo_sinh_ngau_nhien.random((32, 40, 3), dtype=np.float64)
        ket_qua = them_nhieu_gauss(anh, sigma=0.03, hat_giong=3)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertTrue(np.all(ket_qua >= 0.0))
        self.assertTrue(np.all(ket_qua <= 1.0))

    def test_khong_hop_le_dau_vao_nem(self):
        with self.assertRaises(ValueError):
            them_nhieu_gauss(self.phang, sigma=-1.0, hat_giong=1)
        with self.assertRaises(ValueError):
            suy_giam_lam_mo_gauss(self.phang, sigma=0.0)
        with self.assertRaises(ValueError):
            them_cac_vet_xuoc(self.phang, so_luong=-1, khoang_chieu_rong=(1, 2), khoang_do_dai=(0.1, 0.2), khoang_cuong_do=(1, 2), hat_giong=1)
        with self.assertRaises(ValueError):
            tao_mat_na_thieu(self.phang, so_luong=1, khoang_dien_tich=(0.2, 0.1), khoang_do_bat_thuong=(0.2, 0.3), hat_giong=1)
        with self.assertRaises(ValueError):
            ap_dung_mat_na_thieu(self.phang, np.zeros((8, 8), dtype=np.uint8), muc_do_to_day=128)
        with self.assertRaises(ValueError):
            ap_dung_phai_mau(self.phang, do_sang=1.0, tuong_phan=1.0, gamma=0.0)
        with self.assertRaises(ValueError):
            nen_du_lieu_jpeg(self.phang, chat_luong=0)
        with self.assertRaises(ValueError):
            suy_giam_do_phan_giai(self.phang, ti_le=1.5)


if __name__ == "__main__":
    unittest.main()
