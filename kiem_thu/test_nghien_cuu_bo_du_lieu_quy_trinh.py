import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.cau_hinh import CAC_HO_SO, suy_ra_hat_giong
from nghien_cuu.bo_du_lieu.nap import dung_manifest_nguon
from nghien_cuu.bo_du_lieu.manifest import doc_jsonl
from nghien_cuu.bo_du_lieu.quy_trinh import (
    ghep_suy_giam,
    sinh_bo_du_lieu,
    sinh_cap,
    cac_phep_toan_mau,
)
from nghien_cuu.bo_du_lieu.chia import chia_cac_nguon, ghi_cac_chia


class KiemThuQuyTrinhBoDuLieu(unittest.TestCase):
    def setUp(self):
        self.tam_thoi = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam_thoi.name)
        self.thu_muc_nguon = self.thu_muc_goc / "source"
        self.thu_muc_nguon.mkdir()
        bo_sinh_ngau_nhien = np.random.default_rng(19)
        for chi_so in range(10):
            mang = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
            Image.fromarray(mang).save(self.thu_muc_nguon / f"src_{chi_so:02d}.png")
        self.manifest, _, _, _ = dung_manifest_nguon(
            self.thu_muc_nguon,
            self.thu_muc_goc / "out",
            ten_giay_phep="synthetic",
            dong_y="generated",
        )
        self.cac_chia, self.chia_sieu_du_lieu = chia_cac_nguon(
            self.manifest["sources"],
            hat_giong=11,
        )
        ghi_cac_chia(self.thu_muc_goc / "out", self.cac_chia, self.chia_sieu_du_lieu)
        self.nguon = self.manifest["sources"][0]

    def tearDown(self):
        self.tam_thoi.cleanup()

    def test_mau_phep_toan_la_tat_dinh(self):
        dau_tien = cac_phep_toan_mau(CAC_HO_SO["moderate"], hat_giong=123)
        thu_hai = cac_phep_toan_mau(CAC_HO_SO["moderate"], hat_giong=123)
        self.assertEqual(dau_tien, thu_hai)
        for chi_so, phep in enumerate(dau_tien):
            self.assertEqual(phep["seed"], suy_ra_hat_giong(123, phep["name"], chi_so))

    def test_khong_xac_suat_ho_so_tao_ra_khong_phep_toan(self):
        ho_so = {}
        for ten, cau_hinh in CAC_HO_SO["mild"].items():
            if ten == "shuffle_non_jpeg":
                ho_so[ten] = cau_hinh
            else:
                da_cap_nhat = dict(cau_hinh)
                da_cap_nhat["probability"] = 0.0
                ho_so[ten] = da_cap_nhat
        self.assertEqual(cac_phep_toan_mau(ho_so, hat_giong=1), [])

    def test_co_dinh_ho_so_mau_trong_khoang(self):
        ho_so = {}
        for ten, cau_hinh in CAC_HO_SO["mild"].items():
            if ten == "shuffle_non_jpeg":
                ho_so[ten] = cau_hinh
            else:
                da_cap_nhat = dict(cau_hinh)
                da_cap_nhat["probability"] = 1.0
                ho_so[ten] = da_cap_nhat
        cac_phep_toan = cac_phep_toan_mau(ho_so, hat_giong=5)
        cac_ten = [phep["name"] for phep in cac_phep_toan]
        self.assertEqual(set(cac_ten), set(ho_so) - {"shuffle_non_jpeg"})
        self.assertTrue(cac_phep_toan[-1]["name"] == "jpeg")
        theo_ten = {phep["name"]: phep["params"] for phep in cac_phep_toan}
        self.assertLessEqual(theo_ten["noise"]["sigma"], 6.0)
        self.assertGreaterEqual(theo_ten["blur"]["sigma"], 0.4)
        self.assertTrue(1 <= theo_ten["jpeg"]["quality"] <= 100)

    def test_ghep_suy_giam_la_tat_dinh(self):
        cac_phep_toan = cac_phep_toan_mau(CAC_HO_SO["moderate"], hat_giong=77)
        anh_dau_tien, mat_na_dau_tien = ghep_suy_giam(
            np.full((48, 64, 3), 130, dtype=np.uint8),
            cac_phep_toan,
        )
        anh_thu_hai, mat_na_thu_hai = ghep_suy_giam(
            np.full((48, 64, 3), 130, dtype=np.uint8),
            cac_phep_toan,
        )
        np.testing.assert_array_equal(anh_dau_tien, anh_thu_hai)
        np.testing.assert_array_equal(mat_na_dau_tien, mat_na_thu_hai)

    def test_sinh_cap_ghi_tep_va_sieu_du_lieu(self):
        hang = sinh_cap(
            self.nguon,
            self.thu_muc_goc / "out",
            ten_ho_so="moderate",
            ho_so=CAC_HO_SO["moderate"],
            hat_giong=101,
            chia="train",
        )
        dau_ra = self.thu_muc_goc / "out"
        self.assertTrue((dau_ra / "generated" / hang["clean_filename"]).is_file())
        self.assertTrue((dau_ra / "generated" / hang["degraded_filename"]).is_file())
        self.assertEqual(hang["source_id"], self.nguon["source_id"])
        self.assertEqual(hang["split"], "train")
        self.assertEqual(len(hang["sha256_clean"]), 64)
        self.assertEqual(len(hang["sha256_degraded"]), 64)
        self.assertTrue(hang["engine_version"].startswith("phase2"))

    def test_sinh_bo_du_lieu_ton_trong_gioi_han_va_noi_them(self):
        cac_hang, duong_dan = sinh_bo_du_lieu(
            self.manifest,
            self.thu_muc_goc / "out",
            self.cac_chia,
            ten_ho_so="mild",
            hat_giong=11,
            chia="train",
            gioi_han=2,
        )
        self.assertEqual(len(cac_hang), 2)
        self.assertEqual(len(doc_jsonl(duong_dan)), 2)
        hon, duong_dan = sinh_bo_du_lieu(
            self.manifest,
            self.thu_muc_goc / "out",
            self.cac_chia,
            ten_ho_so="severe",
            hat_giong=12,
            chia="train",
            bat_dau=2,
            gioi_han=1,
            noi_them=True,
        )
        self.assertEqual(len(hon), 1)
        self.assertEqual(len(doc_jsonl(duong_dan)), 3)

    def test_khong_hop_le_ho_so_va_gioi_han_nem(self):
        with self.assertRaises(ValueError):
            sinh_bo_du_lieu(
                self.manifest,
                self.thu_muc_goc / "out",
                self.cac_chia,
                ten_ho_so="unknown",
            )
        with self.assertRaises(ValueError):
            sinh_bo_du_lieu(
                self.manifest,
                self.thu_muc_goc / "out",
                self.cac_chia,
                gioi_han=0,
            )
        with self.assertRaises(ValueError):
            cac_phep_toan_mau({"probability": 1.0}, hat_giong=1)


if __name__ == "__main__":
    unittest.main()
