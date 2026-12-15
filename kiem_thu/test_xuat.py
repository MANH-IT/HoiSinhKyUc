import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import Image
except ImportError:
    cv2 = None
    np = None
    Image = None

if cv2 is not None:
    from ma_nguon.xuat import tai_ho_so_icc, in_an_kich_thuoc, luu_in_an


@unittest.skipIf(cv2 is None, "OpenCV/Pillow chua duoc cai dat")
class XuatKiemThu(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(41)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(40, 60, 3),
            dtype=np.uint8,
        )

    def test_luu_png_voi_dpi(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "out.png"
            luu_in_an(duong_dan, self.anh, dpi=300)
            self.assertTrue(duong_dan.exists())
            with Image.open(str(duong_dan)) as anh_pil:
                chieu_rong, chieu_cao = anh_pil.size
                dpi = anh_pil.info.get("dpi")
            self.assertEqual((chieu_rong, chieu_cao), (60, 40))
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 300, delta=2)

    def test_luu_tiff_voi_dpi(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "out.tif"
            luu_in_an(duong_dan, self.anh, dpi=600)
            self.assertTrue(duong_dan.exists())
            with Image.open(str(duong_dan)) as anh_pil:
                dpi = anh_pil.info.get("dpi")
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 600, delta=2)

    def test_luu_jpeg(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "out.jpg"
            luu_in_an(duong_dan, self.anh, dpi=300, chat_luong=90)
            self.assertTrue(duong_dan.exists())

    def test_luu_thang_xam(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "gray.png"
            xam = cv2.cvtColor(self.anh, cv2.COLOR_BGR2GRAY)
            luu_in_an(duong_dan, xam, dpi=300)
            with Image.open(str(duong_dan)) as anh_pil:
                self.assertEqual(anh_pil.mode, "RGB")

    def test_khong_ho_tro_duoi_nem(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                luu_in_an(Path(tmpdir) / "out.bmp", self.anh)

    def test_in_an_kich_thuoc(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "out.png"
            luu_in_an(duong_dan, self.anh, dpi=300)
            chieu_rong, chieu_cao = in_an_kich_thuoc(duong_dan, dpi=300)
            self.assertAlmostEqual(chieu_rong, 60 / 300, places=3)
            self.assertAlmostEqual(chieu_cao, 40 / 300, places=3)

    def test_tai_icc_srgb(self):
        ho_so = tai_ho_so_icc("srgb")
        self.assertIsInstance(ho_so, bytes)
        self.assertGreater(len(ho_so), 0)

    def test_tai_icc_rong(self):
        self.assertIsNone(tai_ho_so_icc(None))
        self.assertIsNone(tai_ho_so_icc(""))
        self.assertIsNone(tai_ho_so_icc("none"))

    def test_tai_icc_thieu_tep_nem(self):
        with self.assertRaises(FileNotFoundError):
            tai_ho_so_icc("/tmp/khong_ton_tai_profile.icc")

    def test_luu_png_voi_icc(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "out.png"
            luu_in_an(duong_dan, self.anh, dpi=300, ho_so_icc="srgb")
            with Image.open(str(duong_dan)) as anh_pil:
                self.assertIsNotNone(anh_pil.info.get("icc_profile"))


if __name__ == "__main__":
    unittest.main()
