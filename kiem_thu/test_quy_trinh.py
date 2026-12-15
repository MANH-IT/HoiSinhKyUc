import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.quy_trinh import CauHinhQuyTrinh, phuc_che_mang


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuQuyTrinh(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(11)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(40, 50, 3),
            dtype=np.uint8,
        )

    def test_phuc_che_mang_cpu(self):
        ket_qua = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(clahe=0.0, phong_to=2, lam_net=0.2),
        )
        self.assertEqual(ket_qua.shape[:2], (80, 100))

    def test_phuc_che_mang_voi_mat_na_mang(self):
        mat_na = np.zeros(self.anh.shape[:2], dtype=np.uint8)
        mat_na[5:15, 5:15] = 255
        ket_qua = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(clahe=0.0),
            mat_na_va_anh=mat_na,
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_khong_hop_le_to_mau_bo_may_nem(self):
        with self.assertRaises(ValueError):
            phuc_che_mang(
                self.anh,
                CauHinhQuyTrinh(
                    clahe=0.0,
                    to_mau=True,
                    bo_may_to_mau="khong_hop_le",
                ),
            )


class KiemThuQuyTrinhCoDieuKien(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(11)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(40, 50, 3),
            dtype=np.uint8,
        )

    def test_phuc_che_mang_mac_dinh_tra_ve_mang(self):
        ket_qua = phuc_che_mang(self.anh, CauHinhQuyTrinh(clahe=0.0))
        self.assertIsInstance(ket_qua, np.ndarray)
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_phuc_che_mang_tra_ve_buoc(self):
        cac_buoc = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(clahe=0.0, lam_net=0.0),
            tra_ve_cac_buoc=True,
        )
        self.assertIsInstance(cac_buoc, dict)
        for khoa in ("input", "preprocessed", "finished"):
            self.assertIn(khoa, cac_buoc)
        self.assertEqual(cac_buoc["finished"].shape, self.anh.shape)

    def test_co_dieu_kien_quy_trinh(self):
        ket_qua = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(clahe=0.0, co_dieu_kien=True),
            co_dieu_kien=True,
        )
        self.assertIsInstance(ket_qua, np.ndarray)
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_co_dieu_kien_buoc_bao_gom_dieu_kien_thong_tin(self):
        cac_buoc = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(clahe=0.0, co_dieu_kien=True),
            tra_ve_cac_buoc=True,
            co_dieu_kien=True,
        )
        self.assertIn("condition_info", cac_buoc)
        for khoa in ("brightness", "contrast", "sharpness", "noise", "defect_ratio"):
            self.assertIn(khoa, cac_buoc["condition_info"])


if __name__ == "__main__":
    unittest.main()
