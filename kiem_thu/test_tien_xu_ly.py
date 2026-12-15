import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.va_anh import va_anh
    from ma_nguon.tien_xu_ly import (
        dieu_chinh_gamma,
        khu_nhieu,
        tang_cuong_tuong_phan,
        tien_xu_ly,
        mat_na_unsharp,
        lanczos_phong_to,
    )


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuTienXuLy(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(7)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(48, 64, 3),
            dtype=np.uint8,
        )

    def test_khu_nhieu_giu_hinh_dang(self):
        for phuong_phap in ("none", "median", "nlm", "bilateral"):
            ket_qua = khu_nhieu(self.anh, phuong_phap=phuong_phap, cuong_do=3)
            self.assertEqual(ket_qua.shape, self.anh.shape)
            self.assertEqual(ket_qua.dtype, np.uint8)

    def test_tuong_phan_va_gamma_giu_hinh_dang(self):
        tuong_phan = tang_cuong_tuong_phan(self.anh, kep_gioi_han=2.0)
        da_dieu_chinh = dieu_chinh_gamma(tuong_phan, gamma=0.8)
        self.assertEqual(da_dieu_chinh.shape, self.anh.shape)
        self.assertEqual(da_dieu_chinh.dtype, np.uint8)

    def test_gamma_huong(self):
        toi_hon = dieu_chinh_gamma(self.anh, gamma=0.8)
        sang_hon = dieu_chinh_gamma(self.anh, gamma=1.2)
        self.assertLess(toi_hon.mean(), self.anh.mean())
        self.assertGreater(sang_hon.mean(), self.anh.mean())

    def test_tien_xu_ly_quy_trinh(self):
        ket_qua = tien_xu_ly(
            self.anh,
            phuong_phap_khu_nhieu="median",
            cuong_do_khu_nhieu=3,
            kep_clahe=2.0,
            gamma=1.0,
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_phong_to_va_lam_net(self):
        da_phong_to = lanczos_phong_to(self.anh, ti_le=2)
        da_lam_net = mat_na_unsharp(da_phong_to, luong=0.5)
        self.assertEqual(da_phong_to.shape[:2], (96, 128))
        self.assertEqual(da_lam_net.shape, da_phong_to.shape)

    def test_thu_cong_phan_xu_ly_khop_opencv(self):
        cac_cua_ta = khu_nhieu(self.anh, phuong_phap="median", cuong_do=3, cach_cai_dat="manual")
        tham_chieu = khu_nhieu(self.anh, phuong_phap="median", cuong_do=3)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )

        thu_cong = tang_cuong_tuong_phan(self.anh, kep_gioi_han=2.0, cach_cai_dat="manual")
        opencv = tang_cuong_tuong_phan(self.anh, kep_gioi_han=2.0)
        self.assertEqual(thu_cong.shape, opencv.shape)
        self.assertEqual(thu_cong.dtype, np.uint8)

    def test_tien_xu_ly_thu_cong_phan_xu_ly(self):
        ket_qua = tien_xu_ly(
            self.anh,
            phuong_phap_khu_nhieu="median",
            kep_clahe=2.0,
            gamma=1.0,
            cach_cai_dat="manual",
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_va_anh_voi_mat_na(self):
        mat_na = np.zeros(self.anh.shape[:2], dtype=np.uint8)
        mat_na[10:20, 10:20] = 255
        ket_qua = va_anh(self.anh, mat_na, ban_kinh=3)
        self.assertEqual(ket_qua.shape, self.anh.shape)


if __name__ == "__main__":
    unittest.main()
