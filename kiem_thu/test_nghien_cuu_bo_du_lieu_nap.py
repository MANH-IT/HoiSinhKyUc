import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.nap import (
    dung_manifest_nguon,
    tai_anh,
    cac_nguon_quet,
)
from nghien_cuu.bo_du_lieu.manifest import doc_json


class KiemThuNapBoDuLieu(unittest.TestCase):
    def setUp(self):
        self.tam_thoi = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam_thoi.name)
        self.thu_muc_nguon = self.thu_muc_goc / "source"
        self.thu_muc_nguon.mkdir()
        bo_sinh_ngau_nhien = np.random.default_rng(5)
        rgb = bo_sinh_ngau_nhien.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        xam = bo_sinh_ngau_nhien.integers(0, 256, size=(40, 56), dtype=np.uint8)
        Image.fromarray(rgb).save(self.thu_muc_nguon / "color.png")
        Image.fromarray(xam).save(self.thu_muc_nguon / "gray.png")
        (self.thu_muc_nguon / "empty.png").write_bytes(b"")

    def tearDown(self):
        self.tam_thoi.cleanup()

    def test_quet_doc_rgb_va_thang_xam(self):
        cac_muc, bao_cao = cac_nguon_quet(self.thu_muc_nguon)
        hop_le = {muc["source_id"]: muc for muc in cac_muc if muc["valid"]}
        self.assertEqual(bao_cao["found"], 3)
        self.assertEqual(bao_cao["valid"], 2)
        self.assertEqual(hop_le["color"]["mode"], "RGB")
        self.assertEqual(hop_le["gray"]["mode"], "L")
        self.assertEqual(hop_le["color"]["width"], 64)
        self.assertEqual(hop_le["color"]["height"], 48)
        self.assertEqual(len(hop_le["color"]["sha256"]), 64)

    def test_rong_tep_la_da_bao_cao(self):
        _, bao_cao = cac_nguon_quet(self.thu_muc_nguon)
        self.assertEqual(bao_cao["empty_or_corrupt"], 1)
        rong = next(
            muc for muc in bao_cao["entries"] if muc["source_id"] == "empty"
        )
        self.assertFalse(rong["valid"])
        self.assertTrue(any("file rong" in van_de for van_de in rong["issues"]))

    def test_hong_tep_la_da_bao_cao(self):
        (self.thu_muc_nguon / "bad.png").write_bytes(b"not an image")
        _, bao_cao = cac_nguon_quet(self.thu_muc_nguon)
        self.assertEqual(bao_cao["empty_or_corrupt"], 2)

    def test_trung_lap_va_ten_tep_va_cham_la_da_bao_cao(self):
        long_nhau = self.thu_muc_nguon / "nested"
        long_nhau.mkdir()
        Image.open(self.thu_muc_nguon / "color.png").save(long_nhau / "color.png")
        _, bao_cao = cac_nguon_quet(self.thu_muc_nguon)
        self.assertEqual(bao_cao["duplicates"], 1)
        self.assertEqual(bao_cao["filename_collisions"], 2)

    def test_dung_nguon_manifest_ghi_tao_tac(self):
        manifest, bao_cao, duong_dan_manifest, duong_dan_bao_cao = dung_manifest_nguon(
            self.thu_muc_nguon,
            self.thu_muc_goc / "out",
            ten_giay_phep="synthetic",
            dong_y="generated",
        )
        self.assertEqual(manifest["source_count"], 2)
        self.assertTrue(duong_dan_manifest.is_file())
        self.assertTrue(duong_dan_bao_cao.is_file())
        tai_lai = doc_json(duong_dan_manifest)
        self.assertEqual(len(tai_lai["sources"]), bao_cao["valid"])

    def test_tai_anh_kiem_tra_chieu_va_hau_to(self):
        da_tai = tai_anh(self.thu_muc_nguon / "color.png", kich_thuoc_toi_thieu=16, kich_thuoc_toi_da=100)
        self.assertEqual(da_tai["array"].dtype, np.uint8)
        self.assertEqual(da_tai["array"].shape, (48, 64, 3))
        with self.assertRaises(ValueError):
            tai_anh(self.thu_muc_nguon / "color.png", kich_thuoc_toi_thieu=64)
        with self.assertRaises(ValueError):
            tai_anh(self.thu_muc_nguon / "empty.png")
        khong_ro = self.thu_muc_goc / "unknown.txt"
        khong_ro.write_bytes(b"x")
        with self.assertRaises(ValueError):
            tai_anh(khong_ro)


if __name__ == "__main__":
    unittest.main()
