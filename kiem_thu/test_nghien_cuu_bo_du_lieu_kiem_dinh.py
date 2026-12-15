import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.cau_hinh import CAC_HO_SO
from nghien_cuu.bo_du_lieu.nap import dung_manifest_nguon
from nghien_cuu.bo_du_lieu.manifest import doc_json, doc_jsonl, ghi_json, ghi_jsonl
from nghien_cuu.bo_du_lieu.quy_trinh import sinh_bo_du_lieu
from nghien_cuu.bo_du_lieu.chia import chia_cac_nguon, ghi_cac_chia
from nghien_cuu.bo_du_lieu.kiem_dinh import xac_thuc_bo_du_lieu


class KiemThuKiemDinhBoDuLieu(unittest.TestCase):
    def setUp(self):
        self.tam_thoi = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam_thoi.name)
        self.thu_muc_nguon = self.thu_muc_goc / "source"
        self.thu_muc_nguon.mkdir()
        bo_sinh_ngau_nhien = np.random.default_rng(23)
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
        self.cac_chia, self.chia_sieu_du_lieu = chia_cac_nguon(
            self.manifest["sources"],
            hat_giong=5,
        )
        ghi_cac_chia(self.dau_ra, self.cac_chia, self.chia_sieu_du_lieu)
        self.cac_hang, _ = sinh_bo_du_lieu(
            self.manifest,
            self.dau_ra,
            self.cac_chia,
            ten_ho_so="moderate",
            hat_giong=5,
            chia="train",
            gioi_han=3,
        )

    def tearDown(self):
        self.tam_thoi.cleanup()

    def test_hop_le_bo_du_lieu_dat(self):
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertTrue(ket_qua["ok"], msg=str(ket_qua["errors"]))
        self.assertEqual(ket_qua["errors"], [])
        self.assertEqual(ket_qua["checks"]["sample_count"], 3)

    def test_thieu_tep_la_da_phat_hien(self):
        hang = self.cac_hang[0]
        (self.dau_ra / "generated" / hang["degraded_filename"]).unlink()
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertFalse(ket_qua["ok"])
        self.assertTrue(any("thieu file degraded" in loi for loi in ket_qua["errors"]))

    def test_hat_giong_khong_khop_la_da_phat_hien(self):
        cac_hang = doc_jsonl(self.dau_ra / "metadata" / "samples.jsonl")
        cac_hang[0]["operations"][0]["seed"] += 1
        ghi_jsonl(self.dau_ra / "metadata" / "samples.jsonl", cac_hang)
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertFalse(ket_qua["ok"])
        self.assertTrue(any("seed operation" in loi for loi in ket_qua["errors"]))

    def test_chia_ro_ri_la_da_phat_hien(self):
        id_nguon = self.cac_hang[0]["source_id"]
        cac_chia = doc_json(self.dau_ra / "splits" / "split_manifest.json")
        du_lieu_chia = {
            ten: doc_json(self.dau_ra / "splits" / f"{ten}.json")
            for ten in ("train", "val", "test")
        }
        du_lieu_chia["val"].append(id_nguon)
        ghi_cac_chia(self.dau_ra, du_lieu_chia, cac_chia)
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertFalse(ket_qua["ok"])
        self.assertTrue(any("nhieu split" in loi for loi in ket_qua["errors"]))

    def test_trung_lap_mau_id_la_da_phat_hien(self):
        cac_hang = doc_jsonl(self.dau_ra / "metadata" / "samples.jsonl")
        cac_hang.append(dict(cac_hang[0]))
        ghi_jsonl(self.dau_ra / "metadata" / "samples.jsonl", cac_hang)
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertFalse(ket_qua["ok"])
        self.assertTrue(any("sample_id trung" in loi for loi in ket_qua["errors"]))

    def test_bi_hong_cap_la_da_phat_hien(self):
        hang = self.cac_hang[0]
        duong_dan = self.dau_ra / "generated" / hang["clean_filename"]
        duong_dan.write_bytes(b"not a png")
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertFalse(ket_qua["ok"])
        self.assertTrue(any("doc loi clean" in loi for loi in ket_qua["errors"]))

    def test_ra_cua_khoang_tham_so_la_da_phat_hien(self):
        cac_hang = doc_jsonl(self.dau_ra / "metadata" / "samples.jsonl")
        da_sua = False
        for phep in cac_hang[0]["operations"]:
            phep_ho_so = CAC_HO_SO[cac_hang[0]["profile"]][phep["name"]]
            for khoa in list(phep["params"]):
                khoa_khoang = f"{khoa}_range"
                if khoa_khoang in phep_ho_so:
                    phep["params"][khoa] = float(phep_ho_so[khoa_khoang][1]) + 999.0
                    da_sua = True
                    break
            if da_sua:
                break
        self.assertTrue(da_sua)
        ghi_jsonl(self.dau_ra / "metadata" / "samples.jsonl", cac_hang)
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertFalse(ket_qua["ok"])
        self.assertTrue(any("ngoai khoang" in loi for loi in ket_qua["errors"]))

    def test_mat_na_ngu_nghia_la_da_xac_thuc(self):
        cac_hang = doc_jsonl(self.dau_ra / "metadata" / "samples.jsonl")
        ten_mat_na = f"masks/{cac_hang[0]['sample_id']}_test.png"
        duong_dan_mat_na = self.dau_ra / "generated" / ten_mat_na
        duong_dan_mat_na.parent.mkdir(parents=True, exist_ok=True)
        mang = np.zeros((48, 64), dtype=np.uint8)
        mang[0, 0] = 128
        Image.fromarray(mang, mode="L").save(duong_dan_mat_na)
        cac_hang[0]["mask_filename"] = ten_mat_na
        ghi_jsonl(self.dau_ra / "metadata" / "samples.jsonl", cac_hang)
        ket_qua = xac_thuc_bo_du_lieu(self.dau_ra)
        self.assertTrue(ket_qua["ok"])
        self.assertTrue(any("trung gian" in canh_bao for canh_bao in ket_qua["warnings"]))


if __name__ == "__main__":
    unittest.main()
