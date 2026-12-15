import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.va_anh import (
        phat_hien_cac_khuyet_diem,
        phat_hien_cac_vet_xuoc,
        mat_na_gian_no,
        va_anh,
        mat_na_tu_cac_khuyet_diem_toi,
        mat_na_tu_cac_khuyet_diem_sang,
    )
    from ma_nguon.quy_trinh import CauHinhQuyTrinh, phuc_che_mang


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuVaAnh(unittest.TestCase):
    def setUp(self):
        self.anh = np.full((40, 50, 3), 128, dtype=np.uint8)
        # Add a dark scratch and a bright spot.
        self.anh[10:12, 5:45, :] = 20
        self.anh[25:30, 20:25, :] = 245

    def test_gian_no_mat_na(self):
        mat_na = np.zeros((8, 8), dtype=np.uint8)
        mat_na[3, 3] = 255
        da_gian_no = mat_na_gian_no(mat_na, so_vong=1, kich_thuoc_nhan=3)
        self.assertGreater(int(da_gian_no.sum()), int(mat_na.sum()))

    def test_mat_na_tu_toi_khuyet_diem(self):
        mat_na = mat_na_tu_cac_khuyet_diem_toi(self.anh, nguong=35)
        self.assertEqual(mat_na.shape, self.anh.shape[:2])
        self.assertGreater(int(mat_na.sum()), 0)

    def test_mat_na_tu_sang_khuyet_diem(self):
        mat_na = mat_na_tu_cac_khuyet_diem_sang(self.anh, nguong=240)
        self.assertEqual(mat_na.shape, self.anh.shape[:2])
        self.assertGreater(int(mat_na.sum()), 0)

    def test_phat_hien_vet_xuoc(self):
        mat_na = phat_hien_cac_vet_xuoc(self.anh)
        self.assertEqual(mat_na.shape, self.anh.shape[:2])
        self.assertGreater(int(mat_na.sum()), 0)

    def test_phat_hien_khuyet_diem_ket_hop(self):
        mat_na = phat_hien_cac_khuyet_diem(
            self.anh,
            nguong_toi=35,
            nguong_sang=235,
            gian_no=1,
        )
        self.assertEqual(mat_na.shape, self.anh.shape[:2])
        self.assertGreater(int(mat_na.sum()), 0)

    def test_phat_hien_khuyet_diem_toi_thieu_dien_tich_bo_loc(self):
        rat_nho = np.zeros((40, 50), dtype=np.uint8)
        rat_nho[5, 5] = 255
        # Should not crash; returns array.
        mat_na = phat_hien_cac_khuyet_diem(
            self.anh,
            nguong_toi=35,
            nguong_sang=235,
            dien_tich_toi_thieu=1000,
        )
        self.assertEqual(mat_na.shape, self.anh.shape[:2])

    def test_va_anh_voi_da_phat_hien_mat_na(self):
        mat_na = phat_hien_cac_khuyet_diem(self.anh)
        ket_qua = va_anh(self.anh, mat_na, ban_kinh=3)
        self.assertEqual(ket_qua.shape, self.anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_quy_trinh_tu_dong_va_anh(self):
        ket_qua = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(
                clahe=0.0,
                va_anh_tu_dong=True,
                lam_net=0.0,
                nguong_lam_net=0.0,
                muot_sac_do=0.0,
                can_bang_trang=0.0,
                phong_to=1,
            ),
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_quy_trinh_tu_dong_va_anh_khong_khuyet_diem(self):
        phang = np.full((20, 20, 3), 128, dtype=np.uint8)
        ket_qua = phuc_che_mang(
            phang,
            CauHinhQuyTrinh(
                clahe=0.0,
                va_anh_tu_dong=True,
                lam_net=0.0,
                nguong_lam_net=0.0,
                muot_sac_do=0.0,
                can_bang_trang=0.0,
                phong_to=1,
            ),
        )
        self.assertEqual(ket_qua.shape, phang.shape)


if __name__ == "__main__":
    unittest.main()
