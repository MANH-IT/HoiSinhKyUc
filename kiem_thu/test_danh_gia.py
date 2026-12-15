import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon import danh_gia


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class DanhGiaKiemThu(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(23)
        self.cac_anh = [
            bo_sinh_ngau_nhien.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
            for _ in range(2)
        ]

    def test_lam_suy_giam_la_tat_dinh_va_thay_doi_anh(self):
        dau_tien = danh_gia.lam_suy_giam(self.cac_anh[0], hat_giong=4)
        thu_hai = danh_gia.lam_suy_giam(self.cac_anh[0], hat_giong=4)
        khac = danh_gia.lam_suy_giam(self.cac_anh[0], hat_giong=5)
        self.assertTrue(np.array_equal(dau_tien, thu_hai))
        self.assertFalse(np.array_equal(dau_tien, khac))
        self.assertFalse(np.array_equal(dau_tien, self.cac_anh[0]))

    def test_so_dang_ky_chua_thu_cong_va_opencv(self):
        cac_ten = set(danh_gia.cac_phuong_phap_mac_dinh())
        self.assertIn("median_manual", cac_ten)
        self.assertIn("median_opencv", cac_ten)
        self.assertIn("clahe_manual", cac_ten)
        self.assertIn("preprocess_manual", cac_ten)

    def test_danh_gia_anh_tra_ve_hang(self):
        cac_phuong_phap = ["identity", "median_opencv", "median_manual"]
        cac_hang = danh_gia.danh_gia_cac_anh(
            self.cac_anh,
            cac_phuong_phap=cac_phuong_phap,
            hat_giong=1,
            lap_lai=1,
        )
        self.assertEqual(len(cac_hang), len(self.cac_anh) * len(cac_phuong_phap))
        for hang in cac_hang:
            for khoa in ("method", "image", "psnr", "ssim", "entropy", "time_ms"):
                self.assertIn(khoa, hang)
            self.assertGreaterEqual(hang["time_ms"], 0.0)

    def test_khong_ro_phuong_phap_nem(self):
        with self.assertRaises(ValueError):
            danh_gia.danh_gia_cac_anh(self.cac_anh, cac_phuong_phap=["khong_ton_tai"])

    def test_tom_tat_trung_binh_theo_phuong_phap(self):
        cac_hang = danh_gia.danh_gia_cac_anh(
            self.cac_anh,
            cac_phuong_phap=["identity"],
            hat_giong=1,
            lap_lai=1,
        )
        tom_tat = danh_gia.tom_tat_hoa(cac_hang)
        self.assertEqual(len(tom_tat), 1)
        self.assertEqual(tom_tat[0]["method"], "identity")
        self.assertEqual(tom_tat[0]["images"], len(self.cac_anh))

    def test_dinh_dang_markdown_chua_cot(self):
        cac_hang = danh_gia.danh_gia_cac_anh(
            self.cac_anh,
            cac_phuong_phap=["identity"],
            hat_giong=1,
            lap_lai=1,
        )
        bang = danh_gia.markdown_dinh_dang(danh_gia.tom_tat_hoa(cac_hang))
        self.assertIn("| Method |", bang)
        self.assertIn("PSNR (dB)", bang)
        self.assertIn("SSIM", bang)
        self.assertIn("Time (ms)", bang)

    def test_ghi_csv(self):
        cac_hang = danh_gia.danh_gia_cac_anh(
            self.cac_anh,
            cac_phuong_phap=["identity"],
            hat_giong=1,
            lap_lai=1,
        )
        tom_tat = danh_gia.tom_tat_hoa(cac_hang)
        with tempfile.TemporaryDirectory() as thu_muc:
            duong_dan = danh_gia.ghi_csv(Path(thu_muc) / "metrics.csv", tom_tat)
            self.assertTrue(duong_dan.exists())
            van_ban = duong_dan.read_text(encoding="utf-8")
            self.assertIn("method", van_ban)
            self.assertIn("psnr", van_ban)


if __name__ == "__main__":
    unittest.main()
