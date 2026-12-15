import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.cac_mo_hinh_ai import (
        BoToMauCaffe,
        BoPhucCheCodeformer,
        BoPhucCheMat,
        KhongSanCoMoHinh,
        BoPhongToRealesrgan,
    )


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuMoHinhAi(unittest.TestCase):
    def setUp(self):
        self.anh = np.full((32, 32, 3), 128, dtype=np.uint8)

    def test_thieu_gfpgan_mo_hinh_nem(self):
        bo_phuc_che = BoPhucCheMat("/tmp/khong_ton_tai_gfpgan.pth")
        with self.assertRaises(KhongSanCoMoHinh):
            bo_phuc_che.phuc_che(self.anh)

    def test_thieu_realesrgan_mo_hinh_nem(self):
        bo_phong_to = BoPhongToRealesrgan("/tmp/khong_ton_tai_realesrgan.pth")
        with self.assertRaises(KhongSanCoMoHinh):
            bo_phong_to.phong_to(self.anh)

    def test_thieu_codeformer_mo_hinh_nem(self):
        bo_phuc_che = BoPhucCheCodeformer("/tmp/khong_ton_tai_codeformer.pth")
        with self.assertRaises(KhongSanCoMoHinh):
            bo_phuc_che.phuc_che(self.anh)

    def test_thieu_to_mau_mo_hinh_nem(self):
        bo_to_mau = BoToMauCaffe(
            "/tmp/khong_ton_tai.prototxt",
            "/tmp/khong_ton_tai.caffemodel",
            "/tmp/khong_ton_tai.npy",
        )
        with self.assertRaises(KhongSanCoMoHinh):
            bo_to_mau.to_mau(self.anh)


if __name__ == "__main__":
    unittest.main()
