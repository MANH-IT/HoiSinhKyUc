import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.hau_ky import (
        can_bang_trang_tu_dong,
        ket_thuc,
        sac_do_muot,
    )
    from ma_nguon.tien_xu_ly import mat_na_unsharp


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuHauKy(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(23)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(48, 64, 3),
            dtype=np.uint8,
        )

    def test_muot_sac_do_giu_hinh_dang_va_kieu_du_lieu(self):
        ket_qua = sac_do_muot(self.anh, cuong_do=0.6)
        self.assertEqual(ket_qua.shape, self.anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_muot_sac_do_khong_cuong_do_tra_ve_sao_chep(self):
        ket_qua = sac_do_muot(self.anh, cuong_do=0.0)
        self.assertTrue(np.array_equal(ket_qua, self.anh))
        self.assertIsNot(ket_qua, self.anh)

    def test_muot_sac_do_giu_do_choi(self):
        gradient = np.tile(
            np.linspace(40, 210, 64, dtype=np.uint8),
            (48, 1),
        )
        anh = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
        anh[:, :, 0] = np.clip(anh[:, :, 0].astype(np.int16) + 15, 0, 255)
        ket_qua = sac_do_muot(anh, cuong_do=0.8)
        truoc = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY).astype(np.int16)
        sau = cv2.cvtColor(ket_qua, cv2.COLOR_BGR2GRAY).astype(np.int16)
        delta_toi_da = np.abs(truoc - sau).max()
        self.assertLessEqual(delta_toi_da, 3)

    def test_muot_sac_do_giam_mau_do_trai(self):
        anh_nhieu = cv2.GaussianBlur(self.anh, (0, 0), 2.0)
        ket_qua = sac_do_muot(anh_nhieu, cuong_do=1.0)
        lab_truoc = cv2.cvtColor(anh_nhieu, cv2.COLOR_BGR2LAB)
        lab_sau = cv2.cvtColor(ket_qua, cv2.COLOR_BGR2LAB)
        do_trai_truoc = lab_truoc[:, :, 1:].std()
        do_trai_sau = lab_sau[:, :, 1:].std()
        self.assertLess(do_trai_sau, do_trai_truoc)

    def test_tu_dong_trang_can_bang_giam_ep_kieu(self):
        gradient = np.tile(
            np.linspace(40, 210, 32, dtype=np.uint8),
            (32, 1),
        )
        ep_kieu = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
        ep_kieu[:, :, 0] = np.clip(ep_kieu[:, :, 0].astype(np.int16) + 45, 0, 255)
        ep_kieu[:, :, 1] = np.clip(ep_kieu[:, :, 1].astype(np.int16) + 20, 0, 255)
        ket_qua = can_bang_trang_tu_dong(ep_kieu, cuong_do=1.0)
        truoc_do_trai = float(
            np.ptp([ep_kieu[:, :, c].mean() for c in range(3)])
        )
        sau_do_trai = float(
            np.ptp([ket_qua[:, :, c].mean() for c in range(3)])
        )
        self.assertLess(sau_do_trai, truoc_do_trai)

    def test_tu_dong_trang_can_bang_bo_qua_thang_xam(self):
        xam = np.full((16, 16), 120, dtype=np.uint8)
        ket_qua = can_bang_trang_tu_dong(xam, cuong_do=1.0)
        self.assertTrue(np.array_equal(ket_qua, xam))

    def test_da_lay_nguong_lam_net_de_lai_phang_dien_tich(self):
        phang = np.full((32, 32, 3), 128, dtype=np.uint8)
        ket_qua = mat_na_unsharp(
            phang,
            luong=1.0,
            ban_kinh=2.0,
            nguong=5.0,
        )
        self.assertTrue(np.array_equal(ket_qua, phang))

    def test_ket_thuc_giu_hinh_dang(self):
        ket_qua = ket_thuc(
            self.anh,
            lam_net=0.4,
            muot_sac_do=0.5,
            can_bang_trang=0.2,
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
