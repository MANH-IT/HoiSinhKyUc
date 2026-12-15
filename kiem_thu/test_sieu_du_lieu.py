import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

if cv2 is not None:
    from ma_nguon.sieu_du_lieu import (
        TRANG_THAI_DA_DUYET,
        NHAP_TRANG_THAI,
        TRANG_THAI_DA_XEM_XET,
        dung_ban_ghi,
        tinh_ma_bam,
        cho_xu_ly_danh_sach,
        doc_tep_kem,
        duong_dan_tep_kem,
        cap_nhat_trang_thai,
        xac_minh_nguon,
        ghi_tep_kem,
    )
    from ma_nguon.quy_trinh import CauHinhQuyTrinh, phuc_che_anh


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuSieuDuLieu(unittest.TestCase):
    def setUp(self):
        self.thu_muc_tam = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.thu_muc_tam.name)
        self.duong_dan_dau_vao = self.thu_muc_goc / "input.jpg"
        self.duong_dan_dau_ra = self.thu_muc_goc / "output.png"
        bo_sinh_ngau_nhien = np.random.default_rng(77)
        anh = bo_sinh_ngau_nhien.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(self.duong_dan_dau_vao), anh)
        cau_hinh = CauHinhQuyTrinh(clahe=0.0, lam_net=0.0, phong_to=1)
        phuc_che_anh(
            str(self.duong_dan_dau_vao),
            str(self.duong_dan_dau_ra),
            cau_hinh,
            ghi_sieu_du_lieu=True,
        )

    def tearDown(self):
        self.thu_muc_tam.cleanup()

    def test_tinh_ma_bam_khop_sha256(self):
        ma_bam = hashlib.sha256()
        with self.duong_dan_dau_vao.open("rb") as xu_ly:
            ma_bam.update(xu_ly.read())
        self.assertEqual(tinh_ma_bam(self.duong_dan_dau_vao), ma_bam.hexdigest())

    def test_tep_kem_ton_tai_va_hop_le(self):
        duong_dan = duong_dan_tep_kem(self.duong_dan_dau_ra)
        self.assertTrue(duong_dan.exists())
        ban_ghi = doc_tep_kem(self.duong_dan_dau_ra)
        self.assertIsNotNone(ban_ghi)
        self.assertEqual(ban_ghi["review"]["status"], NHAP_TRANG_THAI)
        self.assertIn("pipeline", ban_ghi)
        self.assertIn("source", ban_ghi)

    def test_tep_kem_luu_ma_bam(self):
        ban_ghi = doc_tep_kem(self.duong_dan_dau_ra)
        self.assertEqual(ban_ghi["source"]["sha256"], tinh_ma_bam(self.duong_dan_dau_vao))

    def test_xac_minh_nguon_dung(self):
        ban_ghi = doc_tep_kem(self.duong_dan_dau_ra)
        self.assertTrue(xac_minh_nguon(ban_ghi, self.duong_dan_dau_vao))

    def test_xac_minh_nguon_sai_tren_da_doi_dau_vao(self):
        khac = self.thu_muc_goc / "other.jpg"
        cv2.imwrite(str(khac), np.zeros((8, 8, 3), dtype=np.uint8))
        ban_ghi = doc_tep_kem(self.duong_dan_dau_ra)
        self.assertFalse(xac_minh_nguon(ban_ghi, khac))

    def test_cap_nhat_trang_thai(self):
        cap_nhat_trang_thai(
            self.duong_dan_dau_ra,
            TRANG_THAI_DA_DUYET,
            nguoi_duyet="tester",
            ghi_chu="ok",
        )
        ban_ghi = doc_tep_kem(self.duong_dan_dau_ra)
        self.assertEqual(ban_ghi["review"]["status"], TRANG_THAI_DA_DUYET)
        self.assertEqual(ban_ghi["review"]["reviewer"], "tester")
        self.assertEqual(ban_ghi["review"]["notes"], "ok")

    def test_cap_nhat_trang_thai_khong_hop_le_nem(self):
        with self.assertRaises(ValueError):
            cap_nhat_trang_thai(self.duong_dan_dau_ra, "khong_hop_le")

    def test_dung_ban_ghi_khong_hop_le_trang_thai_nem(self):
        cau_hinh = CauHinhQuyTrinh()
        with self.assertRaises(ValueError):
            dung_ban_ghi(
                self.duong_dan_dau_vao,
                self.duong_dan_dau_ra,
                cau_hinh,
                trang_thai="khong_hop_le",
            )

    def test_danh_sach_cho_xu_ly(self):
        cac_muc = cho_xu_ly_danh_sach(self.thu_muc_goc)
        self.assertEqual(len(cac_muc), 1)
        self.assertEqual(cac_muc[0][1], NHAP_TRANG_THAI)

    def test_da_duyet_khong_cho_xu_ly(self):
        cap_nhat_trang_thai(self.duong_dan_dau_ra, TRANG_THAI_DA_DUYET)
        cac_muc = cho_xu_ly_danh_sach(self.thu_muc_goc)
        self.assertEqual(len(cac_muc), 0)

    def test_ghi_tep_kem_khu_hoi(self):
        ban_ghi = doc_tep_kem(self.duong_dan_dau_ra)
        duong_dan = ghi_tep_kem(self.duong_dan_dau_ra, ban_ghi)
        self.assertTrue(duong_dan.exists())
        tai_lai = doc_tep_kem(self.duong_dan_dau_ra)
        self.assertEqual(tai_lai["version"], ban_ghi["version"])


if __name__ == "__main__":
    unittest.main()
