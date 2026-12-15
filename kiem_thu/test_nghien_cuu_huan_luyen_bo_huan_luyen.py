import tempfile
import unittest
from pathlib import Path

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.kien_truc import HKRNet
from nghien_cuu.mo_hinh.hkr_net.cau_hinh import CauHinhHkrnet
from nghien_cuu.huan_luyen.diem_luu import diem_luu_moi_nhat
from nghien_cuu.huan_luyen.cau_hinh import CauHinhMatMat, CauHinhBoToiUu, CauHinhHuanLuyen
from nghien_cuu.huan_luyen.bo_huan_luyen import BoHuanLuyen


class BoDuLieuTongHop:
    def __init__(self, so_luong=2, kich_thuoc=16, hat_giong=4):
        bo_sinh_ngau_nhien = np.random.default_rng(hat_giong)
        self.cac_muc = []
        for chi_so in range(so_luong):
            chuan = bo_sinh_ngau_nhien.integers(0, 256, (kich_thuoc, kich_thuoc, 3), dtype=np.uint8)
            chat_luong_thap = np.clip(chuan.astype(np.int16) + bo_sinh_ngau_nhien.integers(-20, 21, (kich_thuoc, kich_thuoc, 3)), 0, 255).astype(np.uint8)
            mat_na = np.zeros((kich_thuoc, kich_thuoc), np.uint8)
            mat_na[3:8, 4:10] = 255
            self.cac_muc.append(
                {
                    "sample_id": f"synthetic-{chi_so}",
                    "source_id": "synthetic",
                    "license": "synthetic",
                    "consent": "granted",
                    "split": "train",
                    "lq": chat_luong_thap,
                    "gt": chuan,
                    "mask": mat_na.astype(np.float32) / 255.0,
                }
            )

    def __len__(self):
        return len(self.cac_muc)

    def __getitem__(self, chi_so):
        return self.cac_muc[int(chi_so)]


def cau_hinh_mo_hinh(*, nhan_biet_mat_na: bool = True) -> CauHinhHkrnet:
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


class KiemThuBoHuanLuyen(unittest.TestCase):
    def setUp(self):
        self.tam = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam.name)

    def tearDown(self):
        self.tam.cleanup()

    def cau_hinh(self, **tham_so_khoa) -> CauHinhHuanLuyen:
        cac_mac_dinh = {
            "chay_id": "trainer-test",
            "seed": 3,
            "so_ky": 1,
            "kich_thuoc_lo": 1,
            "kich_thuoc_manh": 8,
            "thu_muc_diem_luu": str(self.thu_muc_goc),
            "bo_toi_uu": CauHinhBoToiUu(name="adam", ti_le_hoc=0.05),
            "mat_mat": CauHinhMatMat(trong_so_l1=1.0, trong_so_mse=0.0, trong_so_co_mat_na=1.0, trong_so_khong_mat_na=0.0),
        }
        cac_mac_dinh.update(tham_so_khoa)
        return CauHinhHuanLuyen(**cac_mac_dinh)

    def test_huan_luyen_cap_nhat_tham_so_va_giam_mat_mat(self):
        mo_hinh = HKRNet(cau_hinh_mo_hinh())
        truoc = [tham_so_don.data.copy() for tham_so_don in mo_hinh.parameters()]
        bo_huan_luyen = BoHuanLuyen(mo_hinh, self.cau_hinh(), BoDuLieuTongHop())
        lich_su = bo_huan_luyen.train(so_buoc_toi_da=6)
        self.assertEqual(len(lich_su), 6)
        self.assertLess(lich_su[-1]["loss"], lich_su[0]["loss"])
        self.assertTrue(all(np.isfinite(ban_ghi["grad_norm"]) for ban_ghi in lich_su))
        self.assertTrue(any(not np.array_equal(cu, moi) for cu, moi in zip(truoc, mo_hinh.parameters())))
        self.assertEqual(bo_huan_luyen.tom_tat()["step"], 6)
        self.assertEqual(bo_huan_luyen.bo_ghi_log.count(), 6)

    def test_co_dinh_manh_va_gradient_kep_la_da_ap_dung(self):
        cau_hinh = self.cau_hinh(manh_co_dinh=True, kep_gradient=0.01, so_buoc_toi_da=2)
        bo_huan_luyen = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, BoDuLieuTongHop())
        lich_su = bo_huan_luyen.train()
        self.assertEqual(len(lich_su), 2)
        self.assertTrue(all(ban_ghi["grad_norm"] > 0.0 for ban_ghi in lich_su))
        self.assertEqual(len(bo_huan_luyen.bo_ghi_log.path.read_text(encoding="utf-8").splitlines()), 2)

    def test_tiep_tuc_tai_hien_tiep_buoc_nhay_chinh_xac(self):
        cau_hinh = self.cau_hinh(so_buoc_toi_da=2, khoang_diem_luu=1, manh_co_dinh=True)
        bo_du_lieu = BoDuLieuTongHop()
        mo_hinh_dau_tien = HKRNet(cau_hinh_mo_hinh())
        dau_tien = BoHuanLuyen(mo_hinh_dau_tien, cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_goc)

        mo_hinh_thu_hai = HKRNet(cau_hinh_mo_hinh())
        thu_hai = BoHuanLuyen(mo_hinh_thu_hai, cau_hinh, bo_du_lieu)
        thong_tin = thu_hai.load(diem_luu)
        self.assertEqual(thong_tin["step"], 2)

        muc_tiep = bo_du_lieu[0]
        ky_vong = dau_tien.buoc_nhay_huan_luyen(muc_tiep)
        thuc_te = thu_hai.buoc_nhay_huan_luyen(muc_tiep)
        self.assertEqual(thuc_te["loss"], ky_vong["loss"])
        for trai, phai in zip(mo_hinh_dau_tien.parameters(), mo_hinh_thu_hai.parameters()):
            np.testing.assert_array_equal(trai.data, phai.data)

    def test_mo_hinh_khong_co_mat_na_nhan_biet_van_dung_mat_na_cho_mat_mat_trong_so(self):
        cau_hinh = self.cau_hinh(so_buoc_toi_da=2)
        bo_huan_luyen = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh(nhan_biet_mat_na=False)), cau_hinh, BoDuLieuTongHop())
        lich_su = bo_huan_luyen.train()
        self.assertEqual(len(lich_su), 2)
        self.assertGreater(lich_su[0]["masked_count"], 0)

    def test_rong_bo_du_lieu_va_xau_buoc_nhay_muc_tieu_bi_tu_choi(self):
        with self.assertRaises(ValueError):
            BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), self.cau_hinh(), BoDuLieuTongHop(so_luong=0))
        bo_huan_luyen = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), self.cau_hinh(), BoDuLieuTongHop())
        with self.assertRaises(ValueError):
            bo_huan_luyen.train(so_buoc_toi_da=0)


if __name__ == "__main__":
    unittest.main()
