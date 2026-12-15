import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon import cac_chi_so_do


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuChiSoDo(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(11)
        self.anh = bo_sinh_ngau_nhien.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
        self.xam = cv2.cvtColor(self.anh, cv2.COLOR_BGR2GRAY)

    def test_psnr_giong_het_la_vo_han(self):
        self.assertEqual(cac_chi_so_do.psnr(self.anh, self.anh.copy()), float("inf"))

    def test_psnr_da_biet_gia_tri(self):
        tham_chieu = np.zeros((8, 8), dtype=np.uint8)
        do_doi = np.ones((8, 8), dtype=np.uint8)
        ky_vong = 10.0 * np.log10(255.0 ** 2)
        self.assertAlmostEqual(cac_chi_so_do.psnr(tham_chieu, do_doi), ky_vong, places=4)

    def test_mse_va_mae(self):
        tham_chieu = np.zeros((4, 4), dtype=np.uint8)
        anh = np.full((4, 4), 3, dtype=np.uint8)
        self.assertAlmostEqual(cac_chi_so_do.mse(tham_chieu, anh), 9.0)
        self.assertAlmostEqual(cac_chi_so_do.mae(tham_chieu, anh), 3.0)

    def test_ssim_giong_het_la_mot(self):
        self.assertAlmostEqual(cac_chi_so_do.ssim(self.anh, self.anh.copy()), 1.0, places=6)

    def test_ssim_giam_voi_nhieu(self):
        bo_sinh_ngau_nhien = np.random.default_rng(3)
        nhieu = bo_sinh_ngau_nhien.normal(0, 25, self.anh.shape)
        anh_nhieu = np.clip(self.anh + nhieu, 0, 255).astype(np.uint8)
        diem_so = cac_chi_so_do.ssim(self.anh, anh_nhieu)
        self.assertLess(diem_so, 1.0)
        self.assertGreater(diem_so, 0.0)
        self.assertLess(diem_so, cac_chi_so_do.ssim(self.anh, self.anh))

    def test_ssim_day_du_tra_ve_ban_do(self):
        diem_so, ban_do_ssim = cac_chi_so_do.ssim(self.anh, self.anh, day_du=True)
        self.assertAlmostEqual(diem_so, 1.0, places=6)
        self.assertEqual(ban_do_ssim.shape, self.xam.shape)

    def test_entropy_dong_nhat_la_gan_tam(self):
        bo_sinh_ngau_nhien = np.random.default_rng(5)
        dong_nhat = bo_sinh_ngau_nhien.integers(0, 256, size=(128, 128), dtype=np.uint8)
        self.assertAlmostEqual(cac_chi_so_do.entropy(dong_nhat), 8.0, delta=0.1)

    def test_entropy_hang_la_khong(self):
        hang = np.full((16, 16), 42, dtype=np.uint8)
        self.assertAlmostEqual(cac_chi_so_do.entropy(hang), 0.0)

    def test_entropy_da_chuan_hoa(self):
        gia_tri = cac_chi_so_do.entropy(self.anh, da_chuan_hoa=True)
        self.assertLessEqual(gia_tri, 1.0)
        self.assertAlmostEqual(
            gia_tri,
            cac_chi_so_do.entropy(self.anh) / 8.0,
            places=6,
        )

    def test_hinh_dang_khong_khop_nem(self):
        with self.assertRaises(ValueError):
            cac_chi_so_do.psnr(self.anh, self.anh[:20])
        with self.assertRaises(ValueError):
            cac_chi_so_do.ssim(self.anh, self.anh[:20])

    def test_danh_gia_tra_ve_ky_vong_khoa(self):
        cac_gia_tri = cac_chi_so_do.danh_gia(self.anh, self.anh)
        for khoa in ("psnr", "ssim", "mse", "mae", "entropy"):
            self.assertIn(khoa, cac_gia_tri)
        self.assertEqual(cac_gia_tri["mse"], 0.0)
        self.assertEqual(cac_gia_tri["ssim"], 1.0)

    def test_khong_tham_chieu_chi_so_do_nhe_nhang(self):
        cac_gia_tri = cac_chi_so_do.cac_chi_so_do_tham_chieu_khong(self.anh)
        self.assertIn("brisque", cac_gia_tri)
        self.assertIn("niqe", cac_gia_tri)
        for gia_tri in cac_gia_tri.values():
            self.assertTrue(gia_tri is None or isinstance(gia_tri, float))


if __name__ == "__main__":
    unittest.main()
