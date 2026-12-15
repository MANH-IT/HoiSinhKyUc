import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if np is not None:
    from ma_nguon.va_anh_thu_cong import va_anh_khuech_tan, va_anh_mau_ghep, va_anh_fmm
    from ma_nguon.va_anh import phat_hien_cac_khuyet_diem, va_anh
    from ma_nguon.quy_trinh import CauHinhQuyTrinh, phuc_che_mang
    from kich_ban.sinh_bo_du_lieu_khuyet_diem import tao_mau


def _psnr_co_mat_na(goc, ket_qua, mat_na):
    hieu = ket_qua[mat_na].astype(np.float64) - goc[mat_na].astype(np.float64)
    mse = float(np.mean(hieu * hieu))
    if mse <= 0.0:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def _iou(dau_tien, thu_hai):
    trai = dau_tien > 0
    phai = thu_hai > 0
    hop = int(np.count_nonzero(trai | phai))
    if hop == 0:
        return 1.0
    return float(np.count_nonzero(trai & phai) / hop)


@unittest.skipIf(np is None, "NumPy chua duoc cai dat")
class KiemThuVaAnhThuCong(unittest.TestCase):
    def setUp(self):
        chieu_cao, chieu_rong = 96, 96
        y_luoi, x_luoi = np.indices((chieu_cao, chieu_rong))
        self.mat_na = (np.abs(x_luoi - chieu_rong // 2) <= 1).astype(np.uint8) * 255
        self.cac_anh = {
            "gradient": np.where(
                x_luoi < chieu_rong // 2,
                30 + 100 * x_luoi / (chieu_rong / 2),
                180 + 60 * (x_luoi - chieu_rong / 2) / (chieu_rong / 2),
            ).astype(np.uint8),
            "line": np.where(x_luoi < chieu_rong // 2, 40, 210).astype(np.uint8),
            "checker": (((x_luoi // 12 + y_luoi // 12) % 2) * 180 + 40).astype(np.uint8),
        }

    @unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
    def test_fmm_psnr_so_voi_khuech_tan_va_telea(self):
        for ten, anh in self.cac_anh.items():
            with self.subTest(pattern=ten):
                fmm = va_anh_fmm(anh, self.mat_na)
                khuech_tan = va_anh_khuech_tan(anh, self.mat_na)
                telea = cv2.inpaint(anh, self.mat_na, 3, cv2.INPAINT_TELEA)

                fmm_psnr = _psnr_co_mat_na(anh, fmm, self.mat_na > 0)
                psnr_khuech_tan = _psnr_co_mat_na(anh, khuech_tan, self.mat_na > 0)
                telea_psnr = _psnr_co_mat_na(anh, telea, self.mat_na > 0)

                self.assertGreaterEqual(fmm_psnr, psnr_khuech_tan)
                self.assertLessEqual(abs(fmm_psnr - telea_psnr), 2.0)

    def test_rong_mat_na_giu_anh(self):
        rong = np.zeros(self.mat_na.shape, dtype=np.uint8)
        mau = np.dstack([self.cac_anh["line"]] * 3)
        for ham in (va_anh_fmm, va_anh_mau_ghep, va_anh_khuech_tan):
            with self.subTest(function=ham.__name__):
                self.assertTrue(np.array_equal(ham(mau, rong), mau))

    def test_khong_hop_le_mat_na_hinh_dang_nem(self):
        for ham in (va_anh_fmm, va_anh_mau_ghep, va_anh_khuech_tan):
            with self.subTest(function=ham.__name__):
                with self.assertRaises(ValueError):
                    ham(self.cac_anh["line"], np.zeros((5, 5), dtype=np.uint8))

    def test_mau_hinh_dang_va_kieu_du_lieu(self):
        mau = np.dstack([self.cac_anh["checker"]] * 3)
        for phuong_phap in ("fmm_manual", "exemplar", "diffusion"):
            with self.subTest(method=phuong_phap):
                ket_qua = va_anh(mau, self.mat_na, ban_kinh=3, phuong_phap=phuong_phap)
                self.assertEqual(ket_qua.shape, mau.shape)
                self.assertEqual(ket_qua.dtype, np.uint8)

    @unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
    def test_thu_cong_phat_hien_khop_opencv_tren_tong_hop_khuyet_diem(self):
        cac_tham_so = dict(
            nguong_toi=60,
            nguong_sang=245,
            gian_no=1,
            bao_gom_cac_vet_xuoc=True,
            dien_tich_toi_thieu=3,
            dien_tich_toi_da=300,
            do_nhay=1.0,
            k_tuong_phan=2.5,
            tuong_phan_cuc_bo=False,
        )
        for chi_so in range(5):
            with self.subTest(sample=chi_so):
                anh, _ = tao_mau(chi_so, 42)
                mat_na_opencv = phat_hien_cac_khuyet_diem(anh, **cac_tham_so)
                mat_na_thu_cong = phat_hien_cac_khuyet_diem(
                    anh, cach_cai_dat="manual", **cac_tham_so
                )
                self.assertGreaterEqual(_iou(mat_na_thu_cong, mat_na_opencv), 0.9)

    @unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
    def test_khong_ai_cau_hinh_dung_thu_cong_phan_xu_ly(self):
        cau_hinh = CauHinhQuyTrinh(
            clahe=0.0,
            lam_net=0.0,
            nguong_lam_net=0.0,
            can_bang_trang=0.0,
            phong_to=1,
            ai_khong=True,
            phuc_che_mat=True,
            to_mau=True,
            dung_phong_to_ai=True,
        )
        self.assertEqual(cau_hinh.phan_xu_ly_dip, "manual")
        self.assertEqual(cau_hinh.phuong_phap_va_anh, "fmm_manual")
        self.assertFalse(cau_hinh.phuc_che_mat)
        self.assertFalse(cau_hinh.to_mau)
        self.assertFalse(cau_hinh.dung_phong_to_ai)

        anh = np.full((40, 40, 3), 150, dtype=np.uint8)
        anh[10:30, 20] = 20
        ket_qua = phuc_che_mang(
            anh,
            cau_hinh,
            mat_na_va_anh=np.where(anh[:, :, 0] < 60, 255, 0).astype(np.uint8),
        )
        self.assertEqual(ket_qua.shape, anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
