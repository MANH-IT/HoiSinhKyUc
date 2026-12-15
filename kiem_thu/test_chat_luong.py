import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.chat_luong import phan_tich, bao_cao_dinh_dang, nhieu, do_net


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuChatLuong(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(31)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(40, 50, 3),
            dtype=np.uint8,
        )

    def test_phan_tich_tra_ve_ky_vong_khoa(self):
        bao_cao = phan_tich(self.anh)
        for khoa in (
            "width",
            "height",
            "brightness",
            "contrast",
            "sharpness",
            "colorfulness",
            "noise",
        ):
            self.assertIn(khoa, bao_cao)
        self.assertEqual(bao_cao["width"], 50)
        self.assertEqual(bao_cao["height"], 40)
        self.assertGreater(bao_cao["sharpness"], 0)
        self.assertGreater(bao_cao["colorfulness"], 0)

    def test_phan_tich_xu_ly_thang_xam(self):
        xam = cv2.cvtColor(self.anh, cv2.COLOR_BGR2GRAY)
        bao_cao = phan_tich(xam)
        self.assertEqual(bao_cao["width"], 50)
        self.assertIn("clipping", bao_cao)

    def test_dinh_dang_bao_cao_chua_chi_so_do_ten(self):
        bao_cao = bao_cao_dinh_dang(phan_tich(self.anh), phan_tich(self.anh))
        self.assertIn("Laplacian sharpness", bao_cao)
        self.assertIn("Colorfulness", bao_cao)

    def test_do_net_khop_cv2_laplace_trong_mot_phan_tram(self):
        xam = cv2.cvtColor(self.anh, cv2.COLOR_BGR2GRAY)
        tham_chieu = float(cv2.Laplacian(xam, cv2.CV_64F).var())
        hien_tai = do_net(self.anh)
        self.assertLess(abs(hien_tai - tham_chieu) / max(tham_chieu, 1e-9), 0.01)

    def test_nhieu_khop_cv2_gauss_trong_mot_phan_tram(self):
        xam = cv2.cvtColor(self.anh, cv2.COLOR_BGR2GRAY)
        da_lam_muot = cv2.GaussianBlur(xam, (0, 0), sigmaX=1.0)
        phan_du = xam.astype(np.float32) - da_lam_muot.astype(np.float32)
        tham_chieu = float(np.median(np.abs(phan_du)) * 1.4826)
        hien_tai = nhieu(self.anh)
        self.assertLess(abs(hien_tai - tham_chieu) / max(tham_chieu, 1e-9), 0.01)

    def test_chat_luong_khop_tren_thuc_mau_trong_mot_phan_tram(self):
        mau = Path("data/samples/chan_dung_goc.png")
        if not mau.exists():
            self.skipTest("khong co anh mau")
        anh = cv2.imread(str(mau), cv2.IMREAD_COLOR)
        self.assertIsNotNone(anh)
        xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
        net_tham_chieu = float(cv2.Laplacian(xam, cv2.CV_64F).var())
        da_lam_muot = cv2.GaussianBlur(xam, (0, 0), sigmaX=1.0)
        phan_du = xam.astype(np.float32) - da_lam_muot.astype(np.float32)
        nhieu_tham_chieu = float(np.median(np.abs(phan_du)) * 1.4826)
        self.assertLess(
            abs(do_net(anh) - net_tham_chieu) / max(net_tham_chieu, 1e-9),
            0.01,
        )
        self.assertLess(
            abs(nhieu(anh) - nhieu_tham_chieu) / max(nhieu_tham_chieu, 1e-9),
            0.01,
        )


if __name__ == "__main__":
    unittest.main()
