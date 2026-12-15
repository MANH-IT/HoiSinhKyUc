import json
import tempfile
from pathlib import Path

import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.cac_quy_tac_mau import (
        CAC_MAU_DAT_SAN,
        dieu_chinh_hsv_vung,
        ap_dung_cac_quy_tac_mau,
        ap_dung_mau_dat_san,
        tai_cac_quy_tac,
        cac_ten_mau_dat_san,
        quy_tac_mau_dat_san,
        to_lai_vung,
    )
    from ma_nguon.quy_trinh import CauHinhQuyTrinh, phuc_che_mang


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuQuyTacMau(unittest.TestCase):
    def setUp(self):
        self.anh = np.full((32, 40, 3), 120, dtype=np.uint8)
        self.anh[:, :, 1] = 130
        self.anh[:, :, 2] = 110
        self.mat_na = np.zeros((32, 40), dtype=np.uint8)
        self.mat_na[8:24, 10:30] = 255

    def test_dieu_chinh_vung_giu_hinh_dang_va_kieu_du_lieu(self):
        ket_qua = dieu_chinh_hsv_vung(
            self.anh,
            self.mat_na,
            dich_chuyen_sac_thai=15,
            do_bao_hoa=1.2,
            gia_tri=1.1,
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)
        self.assertEqual(ket_qua.dtype, np.uint8)

    def test_dieu_chinh_vung_khong_thay_doi_tra_ve_sao_chep(self):
        ket_qua = dieu_chinh_hsv_vung(self.anh, self.mat_na)
        self.assertTrue(np.array_equal(ket_qua, self.anh))

    def test_dieu_chinh_vung_thay_doi_co_mat_na_diem_anh(self):
        ket_qua = dieu_chinh_hsv_vung(
            self.anh,
            self.mat_na,
            dich_chuyen_sac_thai=30,
        )
        vung = self.mat_na > 0
        self.assertFalse(
            np.array_equal(
                ket_qua[vung],
                self.anh[vung],
            )
        )
        ben_ngoai = self.mat_na == 0
        self.assertTrue(
            np.array_equal(
                ket_qua[ben_ngoai],
                self.anh[ben_ngoai],
            )
        )

    def test_to_lai_vung_di_chuyen_ve_phia_muc_tieu(self):
        muc_tieu = [45, 120, 100]
        ket_qua = to_lai_vung(
            self.anh,
            self.mat_na,
            muc_tieu,
            cuong_do=0.8,
        )
        hsv_truoc = cv2.cvtColor(self.anh, cv2.COLOR_BGR2HSV)
        hsv_sau = cv2.cvtColor(ket_qua, cv2.COLOR_BGR2HSV)
        vung = self.mat_na > 0
        truoc_trung_binh = hsv_truoc[:, :, 0][vung].mean()
        sau_trung_binh = hsv_sau[:, :, 0][vung].mean()
        self.assertNotEqual(truoc_trung_binh, sau_trung_binh)

    def test_to_lai_vung_giu_do_choi(self):
        muc_tieu = [45, 120, 100]
        ket_qua = to_lai_vung(
            self.anh,
            self.mat_na,
            muc_tieu,
            cuong_do=0.8,
        )
        v_truoc = cv2.cvtColor(self.anh, cv2.COLOR_BGR2HSV)[:, :, 2]
        v_sau = cv2.cvtColor(ket_qua, cv2.COLOR_BGR2HSV)[:, :, 2]
        vung = self.mat_na > 0
        delta_toi_da = np.abs(
            v_truoc[vung].astype(np.int16)
            - v_sau[vung].astype(np.int16)
        ).max()
        self.assertLessEqual(delta_toi_da, 1)

    def test_ap_dung_mau_quy_tac_khong_co_tra_ve_sao_chep(self):
        ket_qua = ap_dung_cac_quy_tac_mau(self.anh, None)
        self.assertTrue(np.array_equal(ket_qua, self.anh))
        self.assertIsNot(ket_qua, self.anh)

    def test_ap_dung_mau_quy_tac_danh_sach(self):
        cac_quy_tac = [
            {
                "mask": self.mat_na,
                "hue_shift": 20,
                "saturation": 1.1,
            }
        ]
        ket_qua = ap_dung_cac_quy_tac_mau(self.anh, cac_quy_tac)
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_tai_quy_tac_tu_tep(self):
        cac_quy_tac = [{"mask": None, "hue_shift": 10}]
        with tempfile.TemporaryDirectory() as tmpdir:
            duong_dan = Path(tmpdir) / "rules.json"
            duong_dan.write_text(json.dumps({"rules": cac_quy_tac}), encoding="utf-8")
            da_tai = tai_cac_quy_tac(duong_dan)
            self.assertEqual(da_tai, cac_quy_tac)

    def test_tai_quy_tac_thieu_tep_nem(self):
        with self.assertRaises(FileNotFoundError):
            tai_cac_quy_tac("/tmp/khong_ton_tai_rules.json")

    def test_ap_dung_mau_dat_san(self):
        ket_qua = ap_dung_mau_dat_san(self.anh, self.mat_na, "olive_uniform")
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_ap_dung_mau_dat_san_khong_ro_nem(self):
        with self.assertRaises(ValueError):
            ap_dung_mau_dat_san(self.anh, self.mat_na, "khong_ton_tai")

    def test_quy_trinh_mau_quy_tac(self):
        cac_quy_tac = [{"mask": None, "hue_shift": 12}]
        ket_qua = phuc_che_mang(
            self.anh,
            CauHinhQuyTrinh(clahe=0.0, cac_quy_tac_mau=cac_quy_tac),
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)

    def test_mau_dat_san_khoa(self):
        self.assertIn("olive_uniform", CAC_MAU_DAT_SAN)
        self.assertIn("khaki_uniform", CAC_MAU_DAT_SAN)
        self.assertIn("navy_uniform", CAC_MAU_DAT_SAN)
        self.assertIn("border_guard_green", CAC_MAU_DAT_SAN)
        self.assertIn("coast_guard_blue", CAC_MAU_DAT_SAN)
        self.assertIn("air_force_blue", CAC_MAU_DAT_SAN)
        self.assertIn("militia_brown", CAC_MAU_DAT_SAN)
        self.assertIn("police_green", CAC_MAU_DAT_SAN)

    def test_mau_dat_san_la_tot_tao_thanh(self):
        for ten in cac_ten_mau_dat_san():
            mau_dat_san = CAC_MAU_DAT_SAN[ten]
            self.assertIn("label", mau_dat_san)
            self.assertTrue(mau_dat_san["label"])
            self.assertEqual(len(mau_dat_san["target_color"]), 3)
            self.assertGreaterEqual(mau_dat_san["strength"], 0.0)
            self.assertLessEqual(mau_dat_san["strength"], 1.0)

    def test_mau_dat_san_quy_tac_cau_truc(self):
        quy_tac = quy_tac_mau_dat_san("border_guard_green", mat_na=self.mat_na)
        self.assertEqual(quy_tac["mask"].shape, self.mat_na.shape)
        self.assertEqual(len(quy_tac["target_color"]), 3)
        self.assertAlmostEqual(
            quy_tac["strength"],
            CAC_MAU_DAT_SAN["border_guard_green"]["strength"],
        )

    def test_mau_dat_san_quy_tac_cuong_do_ghi_de(self):
        quy_tac = quy_tac_mau_dat_san("navy_uniform", cuong_do=0.9)
        self.assertAlmostEqual(quy_tac["strength"], 0.9)

    def test_mau_dat_san_quy_tac_khong_ro_nem(self):
        with self.assertRaises(ValueError):
            quy_tac_mau_dat_san("khong_ton_tai")

    def test_ap_dung_mau_dat_san_cuong_do_ghi_de(self):
        ket_qua = ap_dung_mau_dat_san(
            self.anh,
            self.mat_na,
            "air_force_blue",
            cuong_do=0.9,
        )
        self.assertEqual(ket_qua.shape, self.anh.shape)


if __name__ == "__main__":
    unittest.main()
