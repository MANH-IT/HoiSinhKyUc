import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.kien_truc import HKRNet
from nghien_cuu.mo_hinh.hkr_net.cau_hinh import CauHinhHkrnet
from nghien_cuu.huan_luyen.diem_luu import (
    LoiDiemLuu,
    diem_luu_moi_nhat,
    tai_diem_luu,
    phuc_che_bo_sinh_ngau_nhien,
    luu_diem_luu,
)
from nghien_cuu.huan_luyen.cau_hinh import CauHinhHuanLuyen
from nghien_cuu.huan_luyen.cac_bo_toi_uu import dung_bo_toi_uu


def cau_hinh_rat_nho(*, nhan_biet_mat_na: bool = True) -> CauHinhHkrnet:
    return CauHinhHkrnet(
        cac_kenh_co_so=2,
        cac_muc_do=1,
        cac_khoi_bo_ma_hoa=(0,),
        cac_khoi_bo_giai_ma=(0,),
        cac_khoi_nut_that=0,
        dung_chu_y=False,
        nhan_biet_mat_na=nhan_biet_mat_na,
        kich_thuoc_nhan=3,
        seed=7,
    )


class KiemThuDiemLuu(unittest.TestCase):
    def setUp(self):
        self.tam = tempfile.TemporaryDirectory()
        self.duong_dan = Path(self.tam.name) / "checkpoint.json"
        self.cau_hinh_huan_luyen = CauHinhHuanLuyen(chay_id="checkpoint-test", kich_thuoc_manh=8)

    def tearDown(self):
        self.tam.cleanup()

    def _mo_hinh_va_bo_toi_uu(self):
        mo_hinh = HKRNet(cau_hinh_rat_nho())
        bo_toi_uu = dung_bo_toi_uu(mo_hinh.parameters(), self.cau_hinh_huan_luyen.bo_toi_uu)
        return mo_hinh, bo_toi_uu

    def test_lam_tron_chuyen_giu_tham_so_bo_toi_uu_va_bo_sinh_ngau_nhien(self):
        mo_hinh, bo_toi_uu = self._mo_hinh_va_bo_toi_uu()
        for tham_so_don in mo_hinh.parameters():
            tham_so_don.grad = np.random.default_rng(3).random(tham_so_don.shape).astype(np.float32)
        bo_toi_uu.step()
        goc = [tham_so_don.data.copy() for tham_so_don in mo_hinh.parameters()]
        trang_thai_bo_sinh_ngau_nhien = np.random.default_rng(11).bit_generator.state
        luu_diem_luu(
            self.duong_dan,
            mo_hinh=mo_hinh,
            bo_toi_uu=bo_toi_uu,
            cau_hinh=self.cau_hinh_huan_luyen,
            ky=2,
            buoc_nhay=5,
            lich_su=[{"loss": 0.5}],
            trang_thai_bo_sinh_ngau_nhien=trang_thai_bo_sinh_ngau_nhien,
            sieu_du_lieu={"run_id": "checkpoint-test"},
        )
        self.assertFalse((self.duong_dan.parent / (self.duong_dan.name + ".tmp")).exists())

        mo_hinh_da_phuc_che, bo_toi_uu_da_phuc_che = self._mo_hinh_va_bo_toi_uu()
        thong_tin = tai_diem_luu(self.duong_dan, mo_hinh=mo_hinh_da_phuc_che, bo_toi_uu=bo_toi_uu_da_phuc_che)
        self.assertEqual(thong_tin["epoch"], 2)
        self.assertEqual(thong_tin["step"], 5)
        self.assertEqual(thong_tin["config"], self.cau_hinh_huan_luyen)
        self.assertEqual(thong_tin["metadata"], {"run_id": "checkpoint-test"})
        self.assertEqual(thong_tin["history"], [{"loss": 0.5}])
        for truoc, sau in zip(goc, mo_hinh_da_phuc_che.parameters()):
            np.testing.assert_array_equal(truoc, sau.data)
        trang_thai_goc = bo_toi_uu.state_dict()["state"]
        trang_thai_da_phuc_che = bo_toi_uu_da_phuc_che.state_dict()["state"]
        self.assertEqual([sorted(muc) for muc in trang_thai_da_phuc_che], [sorted(muc) for muc in trang_thai_goc])
        for truoc, sau in zip(trang_thai_goc, trang_thai_da_phuc_che):
            for khoa, gia_tri in truoc.items():
                np.testing.assert_array_equal(sau[khoa], gia_tri)
        truoc_ve = np.random.default_rng(11).random(3)
        sau_ve = phuc_che_bo_sinh_ngau_nhien(np.random.default_rng(99), thong_tin["rng_state"]).random(3)
        np.testing.assert_array_equal(truoc_ve, sau_ve)

    def test_moi_nhat_diem_luu_chon_cao_nhat_buoc_nhay(self):
        thu_muc = self.duong_dan.parent
        for buoc_nhay in (1, 10, 2):
            (thu_muc / f"checkpoint-{buoc_nhay}.json").write_text("{}", encoding="utf-8")
        self.assertEqual(diem_luu_moi_nhat(thu_muc).name, "checkpoint-10.json")
        self.assertIsNone(diem_luu_moi_nhat(thu_muc / "missing"))

    def test_khong_hop_le_diem_luu_bi_tu_choi(self):
        mo_hinh, bo_toi_uu = self._mo_hinh_va_bo_toi_uu()
        luu_diem_luu(
            self.duong_dan,
            mo_hinh=mo_hinh,
            bo_toi_uu=bo_toi_uu,
            cau_hinh=self.cau_hinh_huan_luyen,
            ky=0,
            buoc_nhay=1,
            lich_su=[],
        )
        du_lieu_goi = json.loads(self.duong_dan.read_text(encoding="utf-8"))

        with self.assertRaises(LoiDiemLuu):
            tai_diem_luu(self.duong_dan.parent / "absent.json", mo_hinh=mo_hinh, bo_toi_uu=bo_toi_uu)

        du_lieu_goi["version"] = 999
        self.duong_dan.write_text(json.dumps(du_lieu_goi), encoding="utf-8")
        with self.assertRaises(LoiDiemLuu):
            tai_diem_luu(self.duong_dan, mo_hinh=mo_hinh, bo_toi_uu=bo_toi_uu)

        du_lieu_goi["version"] = 1
        du_lieu_goi["model_config"] = cau_hinh_rat_nho(nhan_biet_mat_na=False).to_dict()
        self.duong_dan.write_text(json.dumps(du_lieu_goi), encoding="utf-8")
        with self.assertRaises(LoiDiemLuu):
            tai_diem_luu(self.duong_dan, mo_hinh=mo_hinh, bo_toi_uu=bo_toi_uu)

        du_lieu_goi["model_config"] = cau_hinh_rat_nho().to_dict()
        du_lieu_goi["parameters"][0]["shape"] = [1, 2, 3, 4]
        self.duong_dan.write_text(json.dumps(du_lieu_goi), encoding="utf-8")
        with self.assertRaises(LoiDiemLuu):
            tai_diem_luu(self.duong_dan, mo_hinh=mo_hinh, bo_toi_uu=bo_toi_uu)


if __name__ == "__main__":
    unittest.main()
