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
    from src.export import load_icc_profile, print_size, save_print


@unittest.skipIf(cv2 is None, "OpenCV/Pillow chua duoc cai dat")
class ExportTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.image = rng.integers(
            0,
            256,
            size=(40, 60, 3),
            dtype=np.uint8,
        )

    def test_save_png_with_dpi(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.png"
            save_print(path, self.image, dpi=300)
            self.assertTrue(path.exists())
            with Image.open(str(path)) as pil_image:
                width, height = pil_image.size
                dpi = pil_image.info.get("dpi")
            self.assertEqual((width, height), (60, 40))
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 300, delta=2)

    def test_save_tiff_with_dpi(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.tif"
            save_print(path, self.image, dpi=600)
            self.assertTrue(path.exists())
            with Image.open(str(path)) as pil_image:
                dpi = pil_image.info.get("dpi")
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 600, delta=2)

    def test_save_jpeg(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.jpg"
            save_print(path, self.image, dpi=300, quality=90)
            self.assertTrue(path.exists())

    def test_save_grayscale(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "gray.png"
            gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            save_print(path, gray, dpi=300)
            with Image.open(str(path)) as pil_image:
                self.assertEqual(pil_image.mode, "RGB")

    def test_unsupported_extension_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                save_print(Path(tmpdir) / "out.bmp", self.image)

    def test_print_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.png"
            save_print(path, self.image, dpi=300)
            width, height = print_size(path, dpi=300)
            self.assertAlmostEqual(width, 60 / 300, places=3)
            self.assertAlmostEqual(height, 40 / 300, places=3)

    def test_load_icc_srgb(self):
        profile = load_icc_profile("srgb")
        self.assertIsInstance(profile, bytes)
        self.assertGreater(len(profile), 0)

    def test_load_icc_empty(self):
        self.assertIsNone(load_icc_profile(None))
        self.assertIsNone(load_icc_profile(""))
        self.assertIsNone(load_icc_profile("none"))

    def test_load_icc_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_icc_profile("/tmp/khong_ton_tai_profile.icc")

    def test_save_png_with_icc(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.png"
            save_print(path, self.image, dpi=300, icc_profile="srgb")
            with Image.open(str(path)) as pil_image:
                self.assertIsNotNone(pil_image.info.get("icc_profile"))


if __name__ == "__main__":
    unittest.main()
