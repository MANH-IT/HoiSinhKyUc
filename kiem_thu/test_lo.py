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
    from ma_nguon.lo import (
        dung_bao_cao,
        thu_thap_cac_anh,
        duong_dan_dau_ra_cho,
        xu_ly_lo,
        ghi_bao_cao,
    )
    from ma_nguon.quy_trinh import CauHinhQuyTrinh


@unittest.skipIf(cv2 is None, "OpenCV chua duoc cai dat")
class KiemThuLo(unittest.TestCase):
    def setUp(self):
        self.thu_muc_tam = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.thu_muc_tam.name)
        self.thu_muc_dau_vao = self.thu_muc_goc / "input"
        self.thu_muc_dau_vao.mkdir()
        self.thu_muc_dau_ra = self.thu_muc_goc / "output"

        bo_sinh_ngau_nhien = np.random.default_rng(53)
        self.anh = bo_sinh_ngau_nhien.integers(
            0,
            256,
            size=(24, 32, 3),
            dtype=np.uint8,
        )
        cv2.imwrite(str(self.thu_muc_dau_vao / "a.jpg"), self.anh)
        cv2.imwrite(str(self.thu_muc_dau_vao / "b.png"), self.anh)
        (self.thu_muc_dau_vao / "notes.txt").write_text("ignore", encoding="utf-8")

    def tearDown(self):
        self.thu_muc_tam.cleanup()

    def test_thu_thap_anh_bo_loc_duoi(self):
        cac_anh = thu_thap_cac_anh(self.thu_muc_dau_vao)
        cac_ten = sorted(duong_dan.name for duong_dan in cac_anh)
        self.assertEqual(cac_ten, ["a.jpg", "b.png"])

    def test_thu_thap_anh_de_quy(self):
        long_nhau = self.thu_muc_dau_vao / "sub"
        long_nhau.mkdir()
        cv2.imwrite(str(long_nhau / "c.png"), self.anh)
        phang = thu_thap_cac_anh(self.thu_muc_dau_vao)
        sau = thu_thap_cac_anh(self.thu_muc_dau_vao, de_quy=True)
        self.assertEqual(len(phang), 2)
        self.assertEqual(len(sau), 3)

    def test_thu_thap_anh_don_tep(self):
        cac_anh = thu_thap_cac_anh(self.thu_muc_dau_vao / "a.jpg")
        self.assertEqual(len(cac_anh), 1)

    def test_dau_ra_duong_dan_giu_tuong_doi_cay(self):
        nguon = self.thu_muc_dau_vao / "sub" / "c.jpg"
        muc_tieu = duong_dan_dau_ra_cho(
            nguon,
            self.thu_muc_dau_vao,
            self.thu_muc_dau_ra,
            dinh_dang="png",
        )
        self.assertEqual(
            muc_tieu,
            self.thu_muc_dau_ra / "sub" / "c.png",
        )

    def test_xu_ly_lo_ghi_dau_ra_va_bao_cao(self):
        cau_hinh = CauHinhQuyTrinh(
            clahe=0.0,
            lam_net=0.0,
            nguong_lam_net=0.0,
            muot_sac_do=0.0,
            can_bang_trang=0.0,
            phong_to=1,
        )
        cac_anh = thu_thap_cac_anh(self.thu_muc_dau_vao)
        cac_ket_qua = xu_ly_lo(
            cac_anh,
            self.thu_muc_dau_ra,
            cau_hinh,
            dinh_dang="png",
            dpi=300,
            goc_dau_vao=self.thu_muc_dau_vao,
        )
        bao_cao = dung_bao_cao(cac_ket_qua)
        self.assertEqual(bao_cao["count"], 2)
        self.assertEqual(bao_cao["ok"], 2)
        self.assertEqual(bao_cao["failed"], 0)
        self.assertTrue((self.thu_muc_dau_ra / "a.png").exists())
        self.assertTrue((self.thu_muc_dau_ra / "b.png").exists())
        for muc in cac_ket_qua:
            self.assertIn("before", muc)
            self.assertIn("after", muc)

    def test_xu_ly_lo_bao_cao_loi(self):
        hong = self.thu_muc_dau_vao / "broken.png"
        hong.write_bytes(b"not an image")
        cau_hinh = CauHinhQuyTrinh(clahe=0.0, lam_net=0.0, phong_to=1)
        cac_anh = thu_thap_cac_anh(self.thu_muc_dau_vao)
        cac_ket_qua = xu_ly_lo(
            cac_anh,
            self.thu_muc_dau_ra,
            cau_hinh,
            goc_dau_vao=self.thu_muc_dau_vao,
        )
        cac_loi = [muc for muc in cac_ket_qua if muc["status"] == "error"]
        self.assertEqual(len(cac_loi), 1)
        self.assertIn("broken.png", cac_loi[0]["input"])

    def test_xu_ly_lo_bo_qua_san_co(self):
        cau_hinh = CauHinhQuyTrinh(clahe=0.0, lam_net=0.0, phong_to=1)
        cac_anh = thu_thap_cac_anh(self.thu_muc_dau_vao)
        xu_ly_lo(
            cac_anh,
            self.thu_muc_dau_ra,
            cau_hinh,
            goc_dau_vao=self.thu_muc_dau_vao,
        )
        cac_ket_qua = xu_ly_lo(
            cac_anh,
            self.thu_muc_dau_ra,
            cau_hinh,
            goc_dau_vao=self.thu_muc_dau_vao,
            bo_qua_san_co=True,
        )
        self.assertTrue(
            all(muc["status"] == "skipped" for muc in cac_ket_qua)
        )

    def test_ghi_bao_cao(self):
        cac_ket_qua = [
            {
                "input": "a.jpg",
                "output": "a.png",
                "status": "ok",
                "error": None,
            }
        ]
        duong_dan_bao_cao = self.thu_muc_goc / "report.json"
        bao_cao = ghi_bao_cao(cac_ket_qua, duong_dan_bao_cao)
        self.assertTrue(duong_dan_bao_cao.exists())
        self.assertEqual(bao_cao["ok"], 1)


if __name__ == "__main__":
    unittest.main()
