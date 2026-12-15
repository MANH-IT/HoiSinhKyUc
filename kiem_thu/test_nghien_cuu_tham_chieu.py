import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from nghien_cuu.dip.song_phuong import loc_song_phuong
    from nghien_cuu.dip.mau import bgr_sang_xam, rgb_sang_hsv
    from nghien_cuu.dip.bo_loc import loc_gauss
    from nghien_cuu.dip.lam_net import mat_na_unsharp


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuThamChieuNghienCuu(unittest.TestCase):
    def setUp(self):
        bo_sinh_ngau_nhien = np.random.default_rng(61)
        self.xam = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64), dtype=np.uint8)
        self.mau = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)

    def test_xam_chuyen_doi_khop_opencv(self):
        cac_cua_ta = bgr_sang_xam(self.mau)
        tham_chieu = cv2.cvtColor(self.mau, cv2.COLOR_BGR2GRAY)
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(np.int16) - tham_chieu.astype(np.int16)).max(),
            1,
        )

    def test_hsv_chuyen_doi_khop_opencv_quy_uoc(self):
        cac_cua_ta = rgb_sang_hsv(self.mau)
        tham_chieu = cv2.cvtColor(self.mau, cv2.COLOR_RGB2HSV)
        sac_thai_cua_ta = np.rint(cac_cua_ta[:, :, 0] / 2.0) % 180.0
        do_bao_hoa_cua_ta = np.rint(cac_cua_ta[:, :, 1] * 255.0)
        gia_tri_cua_ta = np.rint(cac_cua_ta[:, :, 2] * 255.0)

        delta_sac_thai = np.abs(sac_thai_cua_ta - tham_chieu[:, :, 0])
        delta_sac_thai = np.minimum(delta_sac_thai, 180.0 - delta_sac_thai)
        self.assertLessEqual(delta_sac_thai.max(), 3)
        self.assertLessEqual(
            np.abs(do_bao_hoa_cua_ta - tham_chieu[:, :, 1]).max(),
            3,
        )
        self.assertLessEqual(
            np.abs(gia_tri_cua_ta - tham_chieu[:, :, 2]).max(),
            3,
        )

    def test_gauss_loc_khop_opencv(self):
        cac_cua_ta = loc_gauss(self.xam, sigma=1.2, ban_kinh=2)
        tham_chieu = cv2.GaussianBlur(
            self.xam,
            (5, 5),
            1.2,
            borderType=cv2.BORDER_REFLECT_101,
        )
        self.assertLessEqual(
            np.abs(cac_cua_ta.astype(np.int16) - tham_chieu.astype(np.int16)).max(),
            2,
        )

    def test_song_phuong_loc_hop_ly_khop_opencv(self):
        cac_cua_ta = loc_song_phuong(
            self.xam,
            ban_kinh=2,
            khong_gian_sigma=1.5,
            khoang_sigma=25.0,
        )
        tham_chieu = cv2.bilateralFilter(self.xam, 5, 25.0, 1.5)
        delta = np.abs(cac_cua_ta.astype(np.float64) - tham_chieu.astype(np.float64))
        self.assertLessEqual(float(delta.mean()), 3.0)
        self.assertLessEqual(float(delta.max()), 25.0)

    def test_unsharp_khop_tuong_minh_opencv_lam_mo_cong_thuc(self):
        cuong_do = 0.8
        sigma = 1.5
        cac_cua_ta = mat_na_unsharp(self.xam, cuong_do=cuong_do, sigma=sigma)
        da_lam_mo = cv2.GaussianBlur(self.xam, (0, 0), sigmaX=sigma)
        ky_vong = np.clip(
            np.rint(
                self.xam.astype(np.float64)
                + cuong_do
                * (self.xam.astype(np.float64) - da_lam_mo.astype(np.float64))
            ),
            0,
            255,
        ).astype(np.uint8)
        delta = np.abs(cac_cua_ta.astype(np.float64) - ky_vong.astype(np.float64))
        self.assertLessEqual(float(delta.mean()), 2.0)
        self.assertLessEqual(float(delta.max()), 10.0)


if __name__ == "__main__":
    unittest.main()
