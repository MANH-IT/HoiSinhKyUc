import tempfile
import unittest
from pathlib import Path

from nghien_cuu.bo_du_lieu.cau_hinh import de_xuat_cac_ti_le_chia
from nghien_cuu.bo_du_lieu.chia import (
    cap_phat_cac_so_luong,
    doc_cac_chia,
    chia_chi_so,
    chia_cac_nguon,
    ghi_cac_chia,
)


class KiemThuChiaBoDuLieu(unittest.TestCase):
    def setUp(self):
        self.cac_nguon = [{"source_id": f"src_{chi_so:02d}"} for chi_so in range(20)]

    def test_de_xuat_ti_le_voi_bo_du_lieu_kich_thuoc(self):
        self.assertEqual(
            de_xuat_cac_ti_le_chia(5)["ratios"],
            {"train": 0.60, "val": 0.20, "test": 0.20},
        )
        self.assertEqual(
            de_xuat_cac_ti_le_chia(30)["ratios"],
            {"train": 0.70, "val": 0.15, "test": 0.15},
        )
        self.assertEqual(
            de_xuat_cac_ti_le_chia(100)["ratios"],
            {"train": 0.80, "val": 0.10, "test": 0.10},
        )
        with self.assertRaises(ValueError):
            de_xuat_cac_ti_le_chia(2)

    def test_cap_phat_so_luong_giu_tong(self):
        cac_so_luong = cap_phat_cac_so_luong(7, {"train": 0.7, "val": 0.2, "test": 0.1})
        self.assertEqual(sum(cac_so_luong.values()), 7)
        with self.assertRaises(ValueError):
            cap_phat_cac_so_luong(10, {"train": 0.5, "val": 0.2, "test": 0.2})

    def test_chia_la_tat_dinh_voi_hat_giong(self):
        dau_tien, _ = chia_cac_nguon(self.cac_nguon, hat_giong=11)
        thu_hai, _ = chia_cac_nguon(self.cac_nguon, hat_giong=11)
        thu_ba, _ = chia_cac_nguon(self.cac_nguon, hat_giong=12)
        self.assertEqual(dau_tien, thu_hai)
        self.assertNotEqual(dau_tien, thu_ba)

    def test_chia_co_khong_nguon_ro_ri(self):
        cac_chia, _ = chia_cac_nguon(self.cac_nguon, hat_giong=11)
        chi_so = chia_chi_so(cac_chia)
        self.assertEqual(len(chi_so), len(self.cac_nguon))
        self.assertEqual(sum(len(ids) for ids in cac_chia.values()), len(self.cac_nguon))

    def test_tuy_chinh_ti_le_la_duoc_ton_trong(self):
        cac_chia, sieu_du_lieu = chia_cac_nguon(
            self.cac_nguon,
            hat_giong=3,
            cac_ti_le={"train": 0.5, "val": 0.25, "test": 0.25},
        )
        self.assertEqual(sieu_du_lieu["ratios"]["train"], 0.5)
        self.assertEqual(len(cac_chia["train"]), 10)
        self.assertEqual(len(cac_chia["val"]), 5)

    def test_chia_tao_tac_khu_hoi(self):
        with tempfile.TemporaryDirectory() as tam_thoi:
            cac_chia, sieu_du_lieu = chia_cac_nguon(self.cac_nguon, hat_giong=11)
            ghi_cac_chia(tam_thoi, cac_chia, sieu_du_lieu)
            cac_chia_da_tai, sieu_du_lieu_da_tai = doc_cac_chia(tam_thoi)
            self.assertEqual(cac_chia_da_tai, cac_chia)
            self.assertEqual(sieu_du_lieu_da_tai["seed"], 11)
            self.assertTrue((Path(tam_thoi) / "splits" / "train.json").is_file())

    def test_trung_lap_nguon_id_la_bi_tu_choi(self):
        cac_nguon = self.cac_nguon + [self.cac_nguon[0]]
        with self.assertRaises(ValueError):
            chia_cac_nguon(cac_nguon, hat_giong=1)


if __name__ == "__main__":
    unittest.main()
