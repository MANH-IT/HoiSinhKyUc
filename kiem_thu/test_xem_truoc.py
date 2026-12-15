import unittest

try:
    import numpy as np
except ImportError:
    np = None

try:
    from ma_nguon.xem_truoc import html_so_sanh
except ImportError:
    html_so_sanh = None


@unittest.skipIf(np is None or html_so_sanh is None, "Thieu OpenCV")
class KiemThuXemTruoc(unittest.TestCase):
    def test_so_sanh_html_co_thanh_truot_va_anh(self):
        truoc = np.zeros((40, 60, 3), dtype=np.uint8)
        sau = np.full((40, 60, 3), 200, dtype=np.uint8)
        html, chieu_cao = html_so_sanh(truoc, sau)
        self.assertIn('type="range"', html)
        self.assertIn("data:image/png;base64,", html)
        self.assertNotIn("__BEFORE__", html)
        self.assertNotIn("__AFTER__", html)
        self.assertGreater(chieu_cao, 0)


if __name__ == "__main__":
    unittest.main()
