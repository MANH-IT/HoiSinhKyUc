import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.va_anh import (
        ap_dung_co_ve,
        tinh_cac_chi_so_do_khuyet_diem,
        phat_hien_cac_khuyet_diem,
        phat_hien_chi_tiet_khuyet_diem,
        la_mat_na_rong,
        thong_ke_mat_na,
        gop_cac_mat_na,
        chuan_hoa_mat_na,
        cac_chi_so_do_phan_doan,
        cac_chi_so_do_khuyet_diem,
        cac_chi_so_do_phat_hien_khuyet_diem,
        cac_chi_so_do_mat_na,
    )
    from ma_nguon.va_anh import cac_chi_so_do_khuyet_diem, cac_chi_so_do_phat_hien_khuyet_diem, cac_chi_so_do_mat_na


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuPhatHienKhuyetDiem(unittest.TestCase):
    def _anh_vet_xuoc(self):
        anh = np.full((64, 80, 3), 150, dtype=np.uint8)
        cv2.line(anh, (8, 20), (70, 24), (25, 25, 25), 1)
        that_nen = np.zeros((64, 80), dtype=np.uint8)
        cv2.line(that_nen, (8, 20), (70, 24), 255, 1)
        return anh, that_nen

    def _anh_bui(self):
        anh = np.full((64, 80, 3), 150, dtype=np.uint8)
        cv2.circle(anh, (24, 30), 2, (245, 245, 245), -1)
        cv2.circle(anh, (56, 48), 2, (20, 20, 20), -1)
        that_nen = np.zeros((64, 80), dtype=np.uint8)
        cv2.circle(that_nen, (24, 30), 2, 255, -1)
        cv2.circle(that_nen, (56, 48), 2, 255, -1)
        return anh, that_nen

    def test_sach_anh_co_khong_khuyet_diem(self):
        anh = np.full((48, 64, 3), 128, dtype=np.uint8)
        mat_na = phat_hien_cac_khuyet_diem(anh, gian_no=0)
        self.assertTrue(la_mat_na_rong(mat_na))
        self.assertEqual(mat_na.shape, anh.shape[:2])
        self.assertEqual(mat_na.dtype, np.uint8)

    def test_tong_hop_vet_xuoc_do_phu_va_f1(self):
        anh, that = self._anh_vet_xuoc()
        mat_na = phat_hien_cac_khuyet_diem(anh, gian_no=0)
        cac_chi_so_do = cac_chi_so_do_phan_doan(mat_na, that)
        self.assertGreaterEqual(cac_chi_so_do["recall"], 0.95)
        self.assertGreaterEqual(cac_chi_so_do["f1"], 0.90)
        self.assertGreater(cac_chi_so_do["precision"], 0.0)

    def test_tong_hop_bui_phat_hien(self):
        anh, that = self._anh_bui()
        mat_na = phat_hien_cac_khuyet_diem(anh, gian_no=0)
        cac_chi_so_do = cac_chi_so_do_phan_doan(mat_na, that)
        self.assertGreaterEqual(cac_chi_so_do["recall"], 0.8)
        self.assertGreater(cac_chi_so_do["tp"], 0)

    def test_tu_nhien_toi_vung_la_da_loc(self):
        anh = np.full((96, 96, 3), 150, dtype=np.uint8)
        cv2.ellipse(anh, (48, 48), (20, 14), 0, 0, 360, (40, 40, 40), -1)
        mat_na = phat_hien_cac_khuyet_diem(anh, gian_no=0)
        self.assertLess((mat_na > 0).sum(), 50)

    def test_thang_xam_dau_vao(self):
        anh = np.full((40, 50), 128, dtype=np.uint8)
        anh[10:12, 5:45] = 20
        mat_na = phat_hien_cac_khuyet_diem(anh, gian_no=0)
        self.assertEqual(mat_na.shape, anh.shape)
        self.assertGreater(int(mat_na.sum()), 0)

    def test_rgb_va_thang_xam_giong_hinh_dang(self):
        rgb = np.full((40, 50, 3), 128, dtype=np.uint8)
        xam = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        mat_na_rgb = phat_hien_cac_khuyet_diem(rgb, gian_no=0)
        mat_na_xam = phat_hien_cac_khuyet_diem(xam, gian_no=0)
        self.assertEqual(mat_na_rgb.shape, mat_na_xam.shape)

    def test_rong_mat_na(self):
        rong = np.zeros((20, 30), dtype=np.uint8)
        self.assertTrue(la_mat_na_rong(rong))
        thong_ke = thong_ke_mat_na(rong)
        self.assertTrue(thong_ke["is_empty"])
        self.assertEqual(thong_ke["defect_pixels"], 0)

    def test_day_du_mat_na(self):
        day_du = np.full((20, 30), 255, dtype=np.uint8)
        thong_ke = thong_ke_mat_na(day_du)
        self.assertFalse(thong_ke["is_empty"])
        self.assertEqual(thong_ke["defect_pixels"], 20 * 30)

    def test_sai_kich_thuoc_mat_na_nem(self):
        anh = np.zeros((20, 30, 3), dtype=np.uint8)
        mat_na = np.zeros((10, 15), dtype=np.uint8)
        with self.assertRaises(ValueError):
            chuan_hoa_mat_na(mat_na, anh.shape)

    def test_do_tin_cay_va_thanh_phan(self):
        anh, _ = self._anh_vet_xuoc()
        cac_chi_tiet = phat_hien_chi_tiet_khuyet_diem(anh, gian_no=0)
        self.assertIn("mask", cac_chi_tiet)
        self.assertIn("confidence_map", cac_chi_tiet)
        self.assertIn("components", cac_chi_tiet)
        self.assertIn("stats", cac_chi_tiet)
        self.assertIn("parameters", cac_chi_tiet)
        self.assertEqual(
            cac_chi_tiet["confidence_map"].shape,
            anh.shape[:2],
        )
        self.assertGreater(len(cac_chi_tiet["components"]), 0)
        thanh_phan = cac_chi_tiet["components"][0]
        for khoa in (
            "area",
            "bbox",
            "aspect_ratio",
            "extent",
            "solidity",
            "local_contrast",
            "kind",
            "confidence",
        ):
            self.assertIn(khoa, thanh_phan)

    def test_duoc_bao_ve_mat_na_loai_bo_vung(self):
        anh, that = self._anh_vet_xuoc()
        duoc_bao_ve = np.zeros(anh.shape[:2], dtype=np.uint8)
        duoc_bao_ve[:, 20:40] = 255
        mat_na = phat_hien_cac_khuyet_diem(anh, gian_no=0, mat_na_duoc_bao_ve=duoc_bao_ve)
        self.assertEqual(int(np.count_nonzero(mat_na & duoc_bao_ve)), 0)

    def test_phan_doan_chi_so_do_hoan_hao(self):
        mat_na = np.zeros((10, 10), dtype=np.uint8)
        mat_na[2:5, 3:7] = 255
        cac_chi_so_do = cac_chi_so_do_phan_doan(mat_na, mat_na.copy())
        self.assertEqual(cac_chi_so_do["tp"], 12)
        self.assertEqual(cac_chi_so_do["fp"], 0)
        self.assertEqual(cac_chi_so_do["fn"], 0)
        self.assertAlmostEqual(cac_chi_so_do["precision"], 1.0)
        self.assertAlmostEqual(cac_chi_so_do["recall"], 1.0)
        self.assertAlmostEqual(cac_chi_so_do["f1"], 1.0)
        self.assertAlmostEqual(cac_chi_so_do["iou"], 1.0)

    def test_phan_doan_chi_so_do_rong_du_doan(self):
        that = np.zeros((8, 8), dtype=np.uint8)
        that[2, 2] = 255
        ket_qua_du_doan = np.zeros((8, 8), dtype=np.uint8)
        cac_chi_so_do = cac_chi_so_do_phan_doan(ket_qua_du_doan, that)
        self.assertEqual(cac_chi_so_do["tp"], 0)
        self.assertEqual(cac_chi_so_do["fn"], 1)
        self.assertAlmostEqual(cac_chi_so_do["recall"], 0.0)

    def test_mat_na_hinh_dang_khong_khop_nem(self):
        du_doan = np.zeros((8, 8), dtype=np.uint8)
        that = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            cac_chi_so_do_phan_doan(du_doan, that)

    def test_gop_va_co_ve(self):
        co_so = np.zeros((16, 16), dtype=np.uint8)
        co_so[4:8, 4:8] = 255
        sua = np.zeros((16, 16), dtype=np.uint8)
        sua[10:12, 10:12] = 255
        da_gop = gop_cac_mat_na(co_so, sua, che_do="add")
        self.assertGreater(int(da_gop.sum()), int(co_so.sum()))
        da_xoa = ap_dung_co_ve(da_gop.copy(), [(11, 11)], ban_kinh=2, che_do="erase")
        self.assertLess(int(da_xoa.sum()), int(da_gop.sum()))
        ve_tay = ap_dung_co_ve(
            np.zeros((16, 16), dtype=np.uint8),
            [(1, 1), (2, 2)],
            ban_kinh=1,
            che_do="add",
        )
        self.assertGreater(int(ve_tay.sum()), 0)

    def test_chi_so_do_bi_danh(self):
        mat_na = np.zeros((6, 6), dtype=np.uint8)
        self.assertEqual(
            cac_chi_so_do_phan_doan(mat_na, mat_na)["f1"],
            tinh_cac_chi_so_do_khuyet_diem(mat_na, mat_na)["f1"],
        )


if __name__ == "__main__":
    unittest.main()
