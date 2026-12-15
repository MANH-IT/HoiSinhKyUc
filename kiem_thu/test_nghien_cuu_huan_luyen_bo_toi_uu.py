import unittest

import numpy as np

from nghien_cuu.mo_hinh.hkr_net.loi import ThamSo
from nghien_cuu.huan_luyen.cau_hinh import CauHinhBoToiUu, CauHinhHuanLuyen
from nghien_cuu.huan_luyen.cac_bo_toi_uu import (
    Adam,
    SGD,
    dung_bo_toi_uu,
    kep_chuan_hoa_dao_ham,
)


class KiemThuCapNhatBoToiUu(unittest.TestCase):
    def test_sgd_cap_nhat_moi_tham_so_voi_da_biet_cong_thuc(self):
        dau_tien = ThamSo(np.array([[1.0, -2.0]], dtype=np.float32))
        thu_hai = ThamSo(np.array([[0.5]], dtype=np.float32))
        dau_tien.grad = np.array([[0.4, -0.2]], dtype=np.float32)
        thu_hai.grad = np.array([[0.1]], dtype=np.float32)
        bo_toi_uu = SGD([dau_tien, thu_hai], CauHinhBoToiUu(name="sgd", ti_le_hoc=0.5))
        so_luong = bo_toi_uu.step()
        self.assertEqual(so_luong, 2)
        np.testing.assert_allclose(dau_tien.data, np.array([[0.8, -1.9]], dtype=np.float32), rtol=1e-6)
        np.testing.assert_allclose(thu_hai.data, np.array([[0.45]], dtype=np.float32), rtol=1e-6)

    def test_sgd_dong_luong_khop_thu_cong_phep_tinh(self):
        tham_so_don = ThamSo(np.array([1.0], dtype=np.float32))
        bo_toi_uu = SGD(
            [tham_so_don], CauHinhBoToiUu(name="sgd", ti_le_hoc=0.1, dong_luong=0.9)
        )
        for gradient in (0.5, 0.2):
            tham_so_don.grad = np.array([gradient], dtype=np.float32)
            bo_toi_uu.step()
        van_toc = 0.0
        ky_vong = 1.0
        for gradient in (0.5, 0.2):
            van_toc = 0.9 * van_toc + gradient
            ky_vong -= 0.1 * van_toc
        self.assertAlmostEqual(float(tham_so_don.data[0]), ky_vong, delta=1e-6)

    def test_adam_khop_thu_cong_cong_thuc_cho_hai_so_buoc(self):
        tham_so_don = ThamSo(np.array([0.0], dtype=np.float32))
        cau_hinh = CauHinhBoToiUu(name="adam", ti_le_hoc=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8)
        bo_toi_uu = Adam([tham_so_don], cau_hinh)
        cac_gradient = (0.2, -0.3)
        ky_vong = 0.0
        m = 0.0
        v = 0.0
        for chi_so_buoc_nhay, gradient in enumerate(cac_gradient, start=1):
            m = 0.9 * m + 0.1 * gradient
            v = 0.999 * v + 0.001 * gradient * gradient
            mu_m = m / (1.0 - 0.9 ** chi_so_buoc_nhay)
            mu_v = v / (1.0 - 0.999 ** chi_so_buoc_nhay)
            ky_vong -= 0.1 * mu_m / (np.sqrt(mu_v) + 1e-8)
            tham_so_don.grad = np.array([gradient], dtype=np.float32)
            bo_toi_uu.step()
        self.assertAlmostEqual(float(tham_so_don.data[0]), ky_vong, delta=1e-5)

    def test_bo_toi_uu_tu_choi_thieu_khong_huu_han_va_sai_hinh_dang_gradient(self):
        tham_so_don = ThamSo(np.ones((2, 3), dtype=np.float32))
        bo_toi_uu = dung_bo_toi_uu([tham_so_don], CauHinhBoToiUu(name="adam"))
        tham_so_don.grad = None
        with self.assertRaises(ValueError):
            bo_toi_uu.step()
        tham_so_don.grad = np.full((2, 3), np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            bo_toi_uu.step()
        tham_so_don.grad = np.zeros((3, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            bo_toi_uu.step()


class KiemThuTrangThaiBoToiUu(unittest.TestCase):
    def test_trang_thai_lam_tron_chuyen_giu_chinh_xac_tham_so_tren_tiep_tuc(self):
        cau_hinh = CauHinhBoToiUu(name="adam", ti_le_hoc=0.01)
        dau_tien = ThamSo(np.array([[0.4, -0.1]], dtype=np.float32))
        thu_hai = ThamSo(np.array([[0.2]], dtype=np.float32))
        bo_toi_uu = dung_bo_toi_uu([dau_tien, thu_hai], cau_hinh)
        dau_tien.grad = np.array([[0.3, -0.2]], dtype=np.float32)
        thu_hai.grad = np.array([[0.7]], dtype=np.float32)
        bo_toi_uu.step()
        anh_chup_nhanh = [phan_tu.data.copy() for phan_tu in (dau_tien, thu_hai)]
        trang_thai = bo_toi_uu.state_dict()

        dau_tien_dung_lai = ThamSo(anh_chup_nhanh[0].copy())
        thu_hai_dung_lai = ThamSo(anh_chup_nhanh[1].copy())
        tiep_tuc = dung_bo_toi_uu([dau_tien_dung_lai, thu_hai_dung_lai], cau_hinh)
        tiep_tuc.load_state_dict(trang_thai)
        dau_tien_dung_lai.grad = np.array([[0.05, 0.06]], dtype=np.float32)
        thu_hai_dung_lai.grad = np.array([[-0.01]], dtype=np.float32)
        tiep_tuc.step()

        dau_tien_ky_vong = ThamSo(anh_chup_nhanh[0].copy())
        thu_hai_ky_vong = ThamSo(anh_chup_nhanh[1].copy())
        tham_chieu = dung_bo_toi_uu([dau_tien_ky_vong, thu_hai_ky_vong], cau_hinh)
        tham_chieu.load_state_dict(trang_thai)
        dau_tien_ky_vong.grad = dau_tien_dung_lai.grad.copy()
        thu_hai_ky_vong.grad = thu_hai_dung_lai.grad.copy()
        tham_chieu.step()
        np.testing.assert_array_equal(dau_tien_dung_lai.data, dau_tien_ky_vong.data)
        np.testing.assert_array_equal(thu_hai_dung_lai.data, thu_hai_ky_vong.data)

    def test_trang_thai_tu_choi_khong_tuong_thich_luoc_do(self):
        tham_so_don = ThamSo(np.ones((2,), dtype=np.float32))
        bo_toi_uu = dung_bo_toi_uu([tham_so_don], CauHinhBoToiUu(name="sgd"))
        trang_thai = bo_toi_uu.state_dict()
        trang_thai["version"] = 999
        with self.assertRaises(ValueError):
            bo_toi_uu.load_state_dict(trang_thai)
        trang_thai["version"] = 1
        trang_thai["name"] = "adam"
        with self.assertRaises(ValueError):
            bo_toi_uu.load_state_dict(trang_thai)


class KiemThuKepGradient(unittest.TestCase):
    def test_kep_dao_ham_chuan_hoa_ti_le_tat_ca_gradient(self):
        dau_tien = ThamSo(np.zeros((2,), dtype=np.float32))
        thu_hai = ThamSo(np.zeros((2,), dtype=np.float32))
        dau_tien.grad = np.array([3.0, 4.0], dtype=np.float32)
        thu_hai.grad = np.array([0.0, 0.0], dtype=np.float32)
        chuan_hoa = kep_chuan_hoa_dao_ham([dau_tien, thu_hai], chuan_hoa_toi_da=2.5)
        self.assertAlmostEqual(chuan_hoa, 5.0)
        np.testing.assert_allclose(dau_tien.grad, np.array([1.5, 2.0]), rtol=1e-6)

    def test_huan_luyen_cau_hinh_tuan_tu_hoa_long_nhau_bo_toi_uu(self):
        cau_hinh = CauHinhHuanLuyen(chay_id="test", bo_toi_uu=CauHinhBoToiUu(name="sgd", ti_le_hoc=0.02))
        da_phuc_che = CauHinhHuanLuyen.from_dict(cau_hinh.to_dict())
        self.assertEqual(da_phuc_che.bo_toi_uu.name, "sgd")
        self.assertEqual(da_phuc_che.bo_toi_uu.ti_le_hoc, 0.02)

    def test_khong_hop_le_bo_toi_uu_cau_hinh_bi_tu_choi(self):
        with self.assertRaises(ValueError):
            CauHinhBoToiUu(name="adam", ti_le_hoc=0.0)
        with self.assertRaises(ValueError):
            CauHinhBoToiUu(name="unknown")


if __name__ == "__main__":
    unittest.main()
