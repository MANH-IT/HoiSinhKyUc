import json
import tempfile
import unittest
from pathlib import Path

from nghien_cuu.huan_luyen.thi_nghiem import (
    BoDuLieuQuaKhopTongHop,
    chay_qua_khop_rat_nho,
    cau_hinh_mo_hinh_qua_khop_rat_nho,
)


class KiemThuThiNghiem(unittest.TestCase):
    def test_rat_nho_qua_khop_tao_ra_thuc_hoc_va_tiep_tuc_bang_chung(self):
        with tempfile.TemporaryDirectory() as thu_muc:
            thu_muc_goc = Path(thu_muc)
            duong_dan_bao_cao = thu_muc_goc / "report.json"
            bao_cao = chay_qua_khop_rat_nho(thu_muc_goc, duong_dan_bao_cao=duong_dan_bao_cao, so_buoc=12)
            huan_luyen = bao_cao["training"]
            tiep_tuc = bao_cao["resume"]
            self.assertEqual(bao_cao["experiment"], "phase4_tiny_overfit")
            self.assertEqual(huan_luyen["steps"], 12)
            self.assertTrue(huan_luyen["loss_decreased"])
            self.assertTrue(huan_luyen["parameters_changed"])
            self.assertTrue(huan_luyen["gradient_finite"])
            self.assertEqual(len(huan_luyen["checkpoints"]), 4)
            self.assertTrue(tiep_tuc["restored_exactly"])
            self.assertTrue(tiep_tuc["next_step_loss_match"])
            self.assertTrue(Path(tiep_tuc["checkpoint"]).is_file())
            du_lieu_goi = json.loads(duong_dan_bao_cao.read_text(encoding="utf-8"))
            self.assertEqual(du_lieu_goi["training"]["steps"], 12)

    def test_bo_du_lieu_va_mo_hinh_cau_hinh_la_tat_dinh(self):
        dau_tien = BoDuLieuQuaKhopTongHop(seed=11)
        thu_hai = BoDuLieuQuaKhopTongHop(seed=11)
        for khoa in ("lq", "gt", "mask"):
            self.assertEqual(dau_tien[0][khoa].shape, thu_hai[0][khoa].shape)
        self.assertTrue((dau_tien[0]["gt"] == thu_hai[0]["gt"]).all())
        self.assertTrue((dau_tien[0]["mask"] == thu_hai[0]["mask"]).all())
        self.assertEqual(cau_hinh_mo_hinh_qua_khop_rat_nho(3), cau_hinh_mo_hinh_qua_khop_rat_nho(3))
        with self.assertRaises(ValueError):
            BoDuLieuQuaKhopTongHop(size=4)


if __name__ == "__main__":
    unittest.main()
