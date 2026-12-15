import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.manifest import ghi_jsonl
from nghien_cuu.huan_luyen.cau_hinh import CauHinhDuLieu
from nghien_cuu.huan_luyen.bo_nap_du_lieu import LoiBoDuLieu, BoDuLieuCap


def ghi_cap(
    thu_muc_goc: Path,
    id_mau: str,
    *,
    chia: str = "train",
    kich_thuoc: int = 16,
    mat_na: bool = True,
    giay_phep: str = "test-licence",
    dong_y: str = "granted",
    mat_na_xau: bool = False,
) -> dict:
    da_sinh = thu_muc_goc / "generated"
    ten_sach = f"clean/{id_mau}.png"
    ten_bi_suy_giam = f"degraded/{id_mau}.png"
    ten_mat_na = f"masks/{id_mau}.png" if mat_na else None
    for tuong_doi, mang in (
        (ten_sach, np.full((kich_thuoc, kich_thuoc, 3), 120, np.uint8)),
        (ten_bi_suy_giam, np.full((kich_thuoc, kich_thuoc, 3), 60, np.uint8)),
    ):
        duong_dan = da_sinh / tuong_doi
        duong_dan.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mang).save(duong_dan)
    if mat_na:
        cac_gia_tri = np.zeros((kich_thuoc, kich_thuoc), np.uint8)
        cac_gia_tri[2:5, 3:6] = 128 if mat_na_xau else 255
        duong_dan = da_sinh / ten_mat_na
        duong_dan.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cac_gia_tri).save(duong_dan)
    return {
        "sample_id": id_mau,
        "source_id": f"src-{id_mau}",
        "license": giay_phep,
        "consent": dong_y,
        "split": chia,
        "width": kich_thuoc,
        "height": kich_thuoc,
        "clean_filename": ten_sach,
        "degraded_filename": ten_bi_suy_giam,
        "mask_filename": ten_mat_na,
    }


def ghi_manifest(thu_muc_goc: Path, cac_hang: list) -> None:
    ghi_jsonl(thu_muc_goc / "metadata" / "samples.jsonl", cac_hang)


class KiemThuBoDuLieuCap(unittest.TestCase):
    def setUp(self):
        self.tam = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam.name)

    def tearDown(self):
        self.tam.cleanup()

    def cau_hinh(self, **tham_so_khoa) -> CauHinhDuLieu:
        return CauHinhDuLieu(root=str(self.thu_muc_goc), **tham_so_khoa)

    def test_binh_thuong_duong_dan_tra_ve_da_xac_thuc_bo_ba(self):
        cac_hang = [
            ghi_cap(self.thu_muc_goc, "a"),
            ghi_cap(self.thu_muc_goc, "b"),
            ghi_cap(self.thu_muc_goc, "c", chia="val"),
        ]
        ghi_manifest(self.thu_muc_goc, cac_hang)
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh())
        self.assertEqual(len(bo_du_lieu), 2)
        phan_tu = bo_du_lieu[0]
        self.assertEqual(phan_tu["sample_id"], "a")
        self.assertEqual(phan_tu["lq"].shape, (16, 16, 3))
        self.assertEqual(phan_tu["lq"].dtype, np.uint8)
        self.assertEqual(phan_tu["mask"].dtype, np.float32)
        self.assertEqual(float(phan_tu["mask"].max()), 1.0)
        self.assertEqual(float(phan_tu["mask"].min()), 0.0)
        self.assertTrue(np.all(phan_tu["lq"] == 60))
        self.assertTrue(np.all(phan_tu["gt"] == 120))
        tom_tat = bo_du_lieu.tom_tat()
        self.assertEqual(tom_tat["count"], 2)
        self.assertEqual(tom_tat["licenses"], ["test-licence"])
        self.assertEqual(tom_tat["consents"], ["granted"])

    def test_thieu_tep_bi_tu_choi(self):
        hang = ghi_cap(self.thu_muc_goc, "a")
        (self.thu_muc_goc / "generated" / hang["degraded_filename"]).unlink()
        ghi_manifest(self.thu_muc_goc, [hang])
        with self.assertRaises(LoiBoDuLieu):
            BoDuLieuCap.from_config(self.cau_hinh())

    def test_bi_hong_anh_bi_tu_choi(self):
        hang = ghi_cap(self.thu_muc_goc, "a")
        (self.thu_muc_goc / "generated" / hang["clean_filename"]).write_bytes(b"not an image")
        ghi_manifest(self.thu_muc_goc, [hang])
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh())
        with self.assertRaises(LoiBoDuLieu):
            bo_du_lieu[0]

    def test_khong_nhi_phan_mat_na_bi_tu_choi(self):
        hang = ghi_cap(self.thu_muc_goc, "a", mat_na_xau=True)
        ghi_manifest(self.thu_muc_goc, [hang])
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh())
        with self.assertRaises(LoiBoDuLieu):
            bo_du_lieu[0]

    def test_chieu_khong_khop_bi_tu_choi(self):
        hang = ghi_cap(self.thu_muc_goc, "a")
        duong_dan = self.thu_muc_goc / "generated" / hang["clean_filename"]
        Image.fromarray(np.full((12, 16, 3), 100, np.uint8)).save(duong_dan)
        ghi_manifest(self.thu_muc_goc, [hang])
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh())
        with self.assertRaises(LoiBoDuLieu):
            bo_du_lieu[0]

    def test_duong_dan_duyet_bi_tu_choi(self):
        hang = ghi_cap(self.thu_muc_goc, "a")
        hang["degraded_filename"] = "../outside.png"
        ghi_manifest(self.thu_muc_goc, [hang])
        with self.assertRaises(LoiBoDuLieu):
            BoDuLieuCap.from_config(self.cau_hinh())

    def test_nguon_goc_co_the_la_noi_long_tuong_minh(self):
        hang = ghi_cap(self.thu_muc_goc, "a", giay_phep="", dong_y="")
        ghi_manifest(self.thu_muc_goc, [hang])
        with self.assertRaises(LoiBoDuLieu):
            BoDuLieuCap.from_config(self.cau_hinh())
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh(yeu_cau_nguon_goc=False))
        self.assertEqual(len(bo_du_lieu), 1)

    def test_gioi_han_va_vang_mat_mat_na(self):
        cac_hang = [ghi_cap(self.thu_muc_goc, "a", mat_na=False), ghi_cap(self.thu_muc_goc, "b", mat_na=False)]
        ghi_manifest(self.thu_muc_goc, cac_hang)
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh(gioi_han=1))
        self.assertEqual(len(bo_du_lieu), 1)
        self.assertTrue(np.all(bo_du_lieu[0]["mask"] == 0.0))

    def test_thieu_sieu_du_lieu_bi_tu_choi(self):
        with self.assertRaises(LoiBoDuLieu):
            BoDuLieuCap.from_config(self.cau_hinh())

    def test_rong_chia_bi_tu_choi(self):
        ghi_manifest(self.thu_muc_goc, [ghi_cap(self.thu_muc_goc, "a", chia="val")])
        with self.assertRaises(LoiBoDuLieu):
            BoDuLieuCap.from_config(self.cau_hinh())


if __name__ == "__main__":
    unittest.main()
