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
class KiemThuDipOpencv(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(11)
        self.xam = bo_sinh_ngau_nhien.integers(0, 256, size=(32, 40), dtype=np.uint8)
        self.mau = bo_sinh_ngau_nhien.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
        self.nhan = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        )

    def test_tich_chap_khop_opencv_loc2d(self):
        cac_cua_ta = dip.tich_chap(self.xam, self.nhan, phan_dem="reflect")
        tham_chieu = cv2.filter2D(
            self.xam,
            cv2.CV_64F,
            self.nhan[::-1, ::-1],
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertEqual(cac_cua_ta.dtype, np.float64)
        self.assertLessEqual(np.abs(cac_cua_ta - tham_chieu).max(), 1e-9)

    def test_tich_chap_tay_da_tinh_nho_ma_tran(self):
        anh = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        nhan = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
        ky_vong = np.array(
            [[7.0, 11.0, 11.0], [17.0, 25.0, 23.0], [19.0, 29.0, 23.0]]
        )
        ket_qua = dip.tich_chap(anh, nhan, phan_dem="constant")
        np.testing.assert_allclose(ket_qua, ky_vong)

    def test_tich_chap_lam_khong_kep_thuc_dau_ra(self):
        anh = np.full((5, 5), 255, dtype=np.uint8)
        nhan = np.full((3, 3), 2.0)
        ket_qua = dip.tich_chap(anh, nhan)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertGreater(float(ket_qua.max()), 255.0)

    def test_dem_bi_danh(self):
        np.testing.assert_array_equal(
            dip.tich_chap(self.xam, self.nhan, phan_dem="zero"),
            dip.tich_chap(self.xam, self.nhan, phan_dem="constant"),
        )
        np.testing.assert_array_equal(
            dip.tich_chap(self.xam, self.nhan, phan_dem="replicate"),
            dip.tich_chap(self.xam, self.nhan, phan_dem="edge"),
        )

    def test_gauss_nhan_bi_danh_va_kiem_dinh(self):
        a = dip.nhan_gauss(5, 1.0)
        b = dip.nhan_gauss(kich_thuoc_nhan=5, sigma=1.0)
        c = dip.nhan_gauss(kich_thuoc=5, sigma=1.0)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(a, c)
        self.assertAlmostEqual(float(a.sum()), 1.0, places=12)
        with self.assertRaises(ValueError):
            dip.nhan_gauss(4, 1.0)
        with self.assertRaises(ValueError):
            dip.nhan_gauss(5, 0.0)

    def test_gauss_loc_khop_opencv(self):
        cac_cua_ta = dip.loc_gauss(self.xam, kich_thuoc_nhan=5, sigma=1.2)
        tham_chieu = cv2.GaussianBlur(
            self.xam,
            (5, 5),
            1.2,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertEqual(cac_cua_ta.dtype, np.uint8)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(int) - tham_chieu.astype(int)).max(), 1
        )

    def test_gauss_loc_giu_thuc_kieu_du_lieu(self):
        anh = self.xam.astype(np.float64) / 255.0
        ket_qua = dip.loc_gauss(anh, 5, 1.2)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertGreaterEqual(float(ket_qua.min()), 0.0)
        self.assertLessEqual(float(ket_qua.max()), 1.0)

    def test_trung_vi_loc_khop_opencv(self):
        cac_cua_ta = dip.loc_trung_vi(self.xam, kich_thuoc_nhan=5)
        tham_chieu = cv2.medianBlur(self.xam, 5)
        self.assertEqual(cac_cua_ta.dtype, np.uint8)
        np.testing.assert_array_equal(cac_cua_ta, tham_chieu)

    def test_trung_vi_loc_kich_thuoc_bi_danh(self):
        np.testing.assert_array_equal(
            dip.loc_trung_vi(self.xam, kich_thuoc_nhan=5),
            dip.loc_trung_vi(self.xam, kich_thuoc=5),
        )

    def test_trung_vi_loc_tu_choi_chan_nhan(self):
        with self.assertRaises(ValueError):
            dip.loc_trung_vi(self.xam, kich_thuoc_nhan=4)

    def test_luoc_do_can_bang_khop_opencv(self):
        cac_cua_ta = dip.can_bang_luoc_do(self.xam)
        tham_chieu = cv2.equalizeHist(self.xam)
        np.testing.assert_array_equal(cac_cua_ta, tham_chieu)

    def test_luoc_do_can_bang_giu_thuc_khoang(self):
        anh = self.xam.astype(np.float64) / 255.0
        ket_qua = dip.can_bang_luoc_do(anh)
        self.assertEqual(ket_qua.dtype, np.float64)
        self.assertGreaterEqual(float(ket_qua.min()), 0.0)
        self.assertLessEqual(float(ket_qua.max()), 1.0)

    def test_sobel_canh_phat_hien_khop_opencv(self):
        x_tham_chieu = cv2.Sobel(self.xam, cv2.CV_64F, 1, 0, ksize=3)
        y_tham_chieu = cv2.Sobel(self.xam, cv2.CV_64F, 0, 1, ksize=3)
        bien_do_tham_chieu = np.sqrt(x_tham_chieu ** 2 + y_tham_chieu ** 2)

        tho = dip.phat_hien_canh_sobel(self.xam, chuan_hoa=False)
        self.assertEqual(tho.dtype, np.float64)
        self.assertLessEqual(np.abs(tho - bien_do_tham_chieu).max(), 1)

        da_chuan_hoa = dip.phat_hien_canh_sobel(self.xam, chuan_hoa=True)
        ky_vong = np.clip(np.rint(bien_do_tham_chieu / bien_do_tham_chieu.max() * 255), 0, 255)
        self.assertEqual(da_chuan_hoa.dtype, np.uint8)
        self.assertLessEqual(
            np.abs(da_chuan_hoa.astype(int) - ky_vong.astype(int)).max(), 1
        )

    def test_sobel_canh_phat_hien_tra_ve_gradient(self):
        gx, gy, bien_do = dip.phat_hien_canh_sobel(
            self.xam, tra_ve_cac_gradient=True
        )
        self.assertEqual(gx.dtype, np.float64)
        self.assertEqual(gy.dtype, np.float64)
        self.assertEqual(bien_do.dtype, np.uint8)
        self.assertEqual(bien_do.shape, self.xam.shape)

    def test_an_mon_va_gian_no_khop_opencv(self):
        nhan = np.ones((3, 3), np.uint8)
        an_mon_cua_ta = dip.phep_an_mon(self.xam, kich_thuoc_nhan=3)
        gian_no_cua_ta = dip.phep_gian_no(self.xam, kich_thuoc_nhan=3)
        an_mon_tham_chieu = cv2.erode(
            self.xam, nhan, borderType=cv2.BORDER_REPLICATE
        )
        gian_no_tham_chieu = cv2.dilate(
            self.xam, nhan, borderType=cv2.BORDER_REPLICATE
        )
        np.testing.assert_array_equal(an_mon_cua_ta, an_mon_tham_chieu)
        np.testing.assert_array_equal(gian_no_cua_ta, gian_no_tham_chieu)

    def test_an_mon_gian_no_bi_danh(self):
        np.testing.assert_array_equal(
            dip.an_mon(self.xam, 3), dip.phep_an_mon(self.xam, kich_thuoc_nhan=3)
        )
        np.testing.assert_array_equal(
            dip.gian_no(self.xam, 3), dip.phep_gian_no(self.xam, kich_thuoc_nhan=3)
        )

    def test_hinh_thai_hoc_giu_thuc_va_logic_kieu_du_lieu(self):
        anh = self.xam.astype(np.float64) / 255.0
        self.assertEqual(dip.phep_an_mon(anh, 3).dtype, np.float64)
        self.assertEqual(dip.phep_gian_no(anh, 3).dtype, np.float64)

        mat_na = self.xam > 128
        ket_qua = dip.phep_gian_no(mat_na, 3)
        self.assertEqual(ket_qua.dtype, np.bool_)
        self.assertEqual(ket_qua.shape, mat_na.shape)

    def test_chan_hinh_thai_hoc_nhan_la_ho_tro(self):
        ket_qua = dip.phep_an_mon(self.xam, kich_thuoc_nhan=4)
        self.assertEqual(ket_qua.shape, self.xam.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_mau_tich_chap_giu_hinh_dang(self):
        ket_qua = dip.tich_chap(self.mau, self.nhan)
        self.assertEqual(ket_qua.shape, self.mau.shape)
        self.assertEqual(ket_qua.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()
