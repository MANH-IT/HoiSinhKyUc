import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.phan_tich import phan_tich_bo_du_lieu, ghi_phan_tich
from nghien_cuu.bo_du_lieu.nap import dung_manifest_nguon
from nghien_cuu.bo_du_lieu.manifest import doc_json
from nghien_cuu.bo_du_lieu.quy_trinh import sinh_bo_du_lieu
from nghien_cuu.bo_du_lieu.chia import chia_cac_nguon, ghi_cac_chia
from nghien_cuu.bo_du_lieu.truc_quan_hoa import dung_cac_trang_kiem_tra, tao_trang_so_sanh


class KiemThuPhanTichBoDuLieu(unittest.TestCase):
    def setUp(self):
        self.tam_thoi = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam_thoi.name)
        self.thu_muc_nguon = self.thu_muc_goc / "source"
        self.thu_muc_nguon.mkdir()
        bo_sinh_ngau_nhien = np.random.default_rng(29)
        for chi_so in range(10):
            mang = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
            Image.fromarray(mang).save(self.thu_muc_nguon / f"src_{chi_so:02d}.png")
        self.dau_ra = self.thu_muc_goc / "out"
        self.manifest, _, _, _ = dung_manifest_nguon(
            self.thu_muc_nguon,
            self.dau_ra,
            ten_giay_phep="synthetic",
            dong_y="generated",
        )
        self.cac_chia, self.chia_sieu_du_lieu = chia_cac_nguon(self.manifest["sources"], hat_giong=3)
        ghi_cac_chia(self.dau_ra, self.cac_chia, self.chia_sieu_du_lieu)
        self.cac_hang, _ = sinh_bo_du_lieu(
            self.manifest,
            self.dau_ra,
            self.cac_chia,
            ten_ho_so="moderate",
            hat_giong=3,
            chia="train",
            gioi_han=4,
        )

    def tearDown(self):
        self.tam_thoi.cleanup()

    def test_phan_tich_bo_du_lieu_so_luong_va_phan_phoi(self):
        bao_cao = phan_tich_bo_du_lieu(self.dau_ra)
        self.assertEqual(bao_cao["counts"]["source_images"], 10)
        self.assertEqual(bao_cao["counts"]["generated_pairs"], 4)
        self.assertEqual(bao_cao["counts"]["splits"]["train"], 4)
        self.assertIn("moderate", bao_cao["profile_distribution"])
        self.assertTrue(bao_cao["size_distribution"])
        self.assertTrue(bao_cao["histograms"])
        self.assertTrue(
            bao_cao["scope"].startswith("synthetic degradation statistics")
        )

    def test_tham_so_thong_ke_la_co_mat(self):
        bao_cao = phan_tich_bo_du_lieu(self.dau_ra)
        thong_ke = bao_cao["parameter_statistics"]
        for khoa in (
            "noise_sigma_levels",
            "blur_sigma",
            "scratch_count",
            "missing_count",
            "jpeg_quality",
            "resolution_scale",
            "fading_brightness",
        ):
            self.assertIn(khoa, thong_ke)

    def test_ghi_phan_tich_tao_tao_tac(self):
        bao_cao = ghi_phan_tich(self.dau_ra)
        duong_dan = self.dau_ra / "reports" / "analysis.json"
        self.assertTrue(duong_dan.is_file())
        self.assertEqual(doc_json(duong_dan)["counts"]["generated_pairs"], bao_cao["counts"]["generated_pairs"])

    def test_so_sanh_trang_ghi_png(self):
        hang = self.cac_hang[0]
        sach = np.asarray(
            Image.open(self.dau_ra / "generated" / hang["clean_filename"])
        )
        bi_suy_giam = np.asarray(
            Image.open(self.dau_ra / "generated" / hang["degraded_filename"])
        )
        duong_dan = self.dau_ra / "generated" / "inspection" / "manual.png"
        ket_qua = tao_trang_so_sanh(sach, bi_suy_giam, None, hang, duong_dan)
        self.assertTrue(ket_qua.is_file())
        self.assertEqual(Image.open(ket_qua).format, "PNG")

    def test_dung_kiem_tra_trang(self):
        cac_duong_dan = dung_cac_trang_kiem_tra(self.dau_ra, gioi_han=2)
        self.assertEqual(len(cac_duong_dan), 2)
        self.assertTrue(all(duong_dan.is_file() for duong_dan in cac_duong_dan))


if __name__ == "__main__":
    unittest.main()
