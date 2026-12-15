import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon import dip


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuDip(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(7)
        self.xam = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64), dtype=np.uint8)
        self.mau = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

    def test_hop_lam_mo_khop_opencv(self):
        cac_cua_ta = dip.lam_mo_hop(self.xam, 3)
        tham_chieu = cv2.blur(self.xam, (3, 3), borderType=cv2.BORDER_REFLECT_101)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )

    def test_gauss_nhan_khop_opencv(self):
        cac_cua_ta = dip.nhan_gauss(5, 1.0)
        tham_chieu = np.outer(
            cv2.getGaussianKernel(5, 1.0),
            cv2.getGaussianKernel(5, 1.0),
        )
        self.assertLessEqual(np.abs(cac_cua_ta - tham_chieu).max(), 1e-6)
        self.assertAlmostEqual(float(cac_cua_ta.sum()), 1.0, places=6)

    def test_gauss_lam_mo_khop_opencv(self):
        cac_cua_ta = dip.lam_mo_gauss(self.xam, 5, 1.0)
        tham_chieu = cv2.GaussianBlur(
            self.xam,
            (5, 5),
            1.0,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 2
        )

    def test_trung_vi_loc_khop_opencv(self):
        cac_cua_ta = dip.loc_trung_vi(self.xam, 3, phan_dem="edge")
        tham_chieu = cv2.medianBlur(self.xam, 3)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )

    def test_luoc_do_can_bang_khop_opencv(self):
        cac_cua_ta = dip.can_bang_luoc_do(self.xam)
        tham_chieu = cv2.equalizeHist(self.xam)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 2
        )

    def test_luoc_do_can_bang_dung_day_du_khoang(self):
        ket_qua = dip.can_bang_luoc_do(self.xam)
        self.assertEqual(int(ket_qua.min()), 0)
        self.assertEqual(int(ket_qua.max()), 255)

    def test_clahe_hinh_dang_va_kieu_du_lieu(self):
        ket_qua = dip.clahe(self.xam, kep_gioi_han=2.0, luoi_o_luoi=(8, 8))
        self.assertEqual(ket_qua.shape, self.xam.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_clahe_tang_cuc_bo_tuong_phan(self):
        thap = cv2.resize(
            self.xam,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_LINEAR,
        )
        ket_qua = dip.clahe(thap, kep_gioi_han=2.0, luoi_o_luoi=(8, 8))
        laplace_truoc = cv2.Laplacian(thap, cv2.CV_64F).var()
        laplace_sau = cv2.Laplacian(ket_qua, cv2.CV_64F).var()
        self.assertGreater(laplace_sau, laplace_truoc)

    def test_clahe_hop_ly_khop_opencv(self):
        cac_cua_ta = dip.clahe(self.xam, kep_gioi_han=2.0, luoi_o_luoi=(8, 8))
        tham_chieu = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            self.xam
        )
        a = cac_cua_ta.astype(np.float64).ravel()
        b = tham_chieu.astype(np.float64).ravel()
        tuong_quan = np.corrcoef(a, b)[0, 1]
        self.assertGreater(tuong_quan, 0.8)

    def test_sobel_khop_opencv(self):
        gx, gy = dip.cac_gradient_sobel(self.xam)
        x_tham_chieu = cv2.Sobel(self.xam, cv2.CV_64F, 1, 0, ksize=3)
        y_tham_chieu = cv2.Sobel(self.xam, cv2.CV_64F, 0, 1, ksize=3)
        self.assertLessEqual(np.abs(gx - x_tham_chieu).max(), 1)
        self.assertLessEqual(np.abs(gy - y_tham_chieu).max(), 1)

    def test_sobel_bien_do_kieu_du_lieu(self):
        ket_qua = dip.bien_do_sobel(self.xam)
        self.assertEqual(ket_qua.dtype, np.uint8)
        self.assertEqual(ket_qua.shape, self.xam.shape)

    def test_an_mon_khop_opencv(self):
        cac_cua_ta = dip.an_mon(self.xam, 3)
        tham_chieu = cv2.erode(
            self.xam,
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_REPLICATE,
        )
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )

    def test_gian_no_khop_opencv(self):
        cac_cua_ta = dip.gian_no(self.xam, 3)
        tham_chieu = cv2.dilate(
            self.xam,
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_REPLICATE,
        )
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )

    def test_phep_mo_phep_dong_khop_opencv(self):
        nhan = np.ones((3, 3), np.uint8)
        mo_cac_cua_ta = dip.phep_mo(self.xam, 3)
        mo_tham_chieu = cv2.morphologyEx(
            self.xam,
            cv2.MORPH_OPEN,
            nhan,
            borderType=cv2.BORDER_REPLICATE,
        )
        dong_cac_cua_ta = dip.phep_dong(self.xam, 3)
        dong_tham_chieu = cv2.morphologyEx(
            self.xam,
            cv2.MORPH_CLOSE,
            nhan,
            borderType=cv2.BORDER_REPLICATE,
        )
        self.assertLessEqual(
            np.abs(mo_cac_cua_ta.astype(int) - mo_tham_chieu.astype(int)).max(), 1
        )
        self.assertLessEqual(
            np.abs(dong_cac_cua_ta.astype(int) - dong_tham_chieu.astype(int)).max(), 1
        )

    def test_mau_anh_giu_hinh_dang(self):
        ket_qua = dip.lam_mo_gauss(self.mau, 5, 1.0)
        self.assertEqual(ket_qua.shape, self.mau.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_vien_che_do_lap_tuy_chon(self):
        cac_cua_ta = dip.tich_chap2d(
            self.xam,
            dip.nhan_hop(3),
            phan_dem="edge",
        )
        tham_chieu = cv2.blur(self.xam, (3, 3), borderType=cv2.BORDER_REPLICATE)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )


if __name__ == "__main__":
    unittest.main()
