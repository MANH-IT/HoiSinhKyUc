import unittest

import numpy as np

from nghien_cuu.mo_hinh.hkr_net import HKRNet, CauHinhHkrnet, Tensor, so_luong_cac_tham_so, tom_tat_mo_hinh


class KiemThuCauHinhHkrnet(unittest.TestCase):
    def test_mac_dinh_cau_hinh_la_nho_va_cpu_than_thien(self):
        cau_hinh = CauHinhHkrnet()
        self.assertEqual(cau_hinh.cac_kenh_dau_vao, 3)
        self.assertEqual(cau_hinh.cac_kenh_dau_ra, 3)
        self.assertEqual(cau_hinh.cac_muc_do, 2)
        self.assertTrue(cau_hinh.dung_chu_y)
        self.assertFalse(cau_hinh.nhan_biet_mat_na)

    def test_cau_hinh_tu_choi_khong_hop_le_gia_tri(self):
        with self.assertRaises(ValueError):
            CauHinhHkrnet(cac_kenh_co_so=0)
        with self.assertRaises(ValueError):
            CauHinhHkrnet(cac_muc_do=-1)
        with self.assertRaises(ValueError):
            CauHinhHkrnet(cac_khoi_bo_ma_hoa=(1,))
        with self.assertRaises(ValueError):
            CauHinhHkrnet(kich_thuoc_nhan=2)
        with self.assertRaises(ValueError):
            CauHinhHkrnet(ti_le_phan_du=0.0)

    def test_mat_na_nhan_biet_cau_hinh_dung_bon_dau_vao_kenh(self):
        cau_hinh = CauHinhHkrnet(nhan_biet_mat_na=True)
        self.assertEqual(cau_hinh.cac_kenh_dau_vao, 4)


class KiemThuKhoiTaoHkrnet(unittest.TestCase):
    def test_giong_hat_giong_tao_ra_giong_tham_so(self):
        dau_tien = HKRNet(CauHinhHkrnet(seed=17))
        thu_hai = HKRNet(CauHinhHkrnet(seed=17))
        tham_so_dau_tien = [p.data for p in dau_tien.parameters()]
        tham_so_thu_hai = [p.data for p in thu_hai.parameters()]
        self.assertEqual(len(tham_so_dau_tien), len(tham_so_thu_hai))
        for trai, phai in zip(tham_so_dau_tien, tham_so_thu_hai):
            np.testing.assert_array_equal(trai, phai)

    def test_khac_hat_giong_tao_ra_khac_tham_so(self):
        dau_tien = HKRNet(CauHinhHkrnet(seed=17))
        thu_hai = HKRNet(CauHinhHkrnet(seed=18))
        tham_so_dau_tien = [p.data for p in dau_tien.parameters()]
        tham_so_thu_hai = [p.data for p in thu_hai.parameters()]
        self.assertTrue(
            any(not np.array_equal(trai, phai) for trai, phai in zip(tham_so_dau_tien, tham_so_thu_hai))
        )

    def test_tham_so_so_luong_la_on_dinh(self):
        mo_hinh = HKRNet(CauHinhHkrnet())
        self.assertGreater(so_luong_cac_tham_so(mo_hinh), 1000)
        self.assertLess(so_luong_cac_tham_so(mo_hinh), 500000)
        self.assertEqual(so_luong_cac_tham_so(mo_hinh), sum(p.data.size for p in mo_hinh.parameters()))


class KiemThuForwardHkrnet(unittest.TestCase):
    def setUp(self):
        self.mo_hinh = HKRNet(CauHinhHkrnet())

    def test_forward_giu_hinh_dang_khoang_va_kieu_du_lieu(self):
        anh = Tensor(np.random.default_rng(1).random((1, 3, 32, 32)).astype(np.float32))
        ket_qua = self.mo_hinh.forward(anh)
        self.assertEqual(ket_qua.shape, anh.shape)
        self.assertEqual(ket_qua.dtype, np.float32)
        self.assertTrue(np.isfinite(ket_qua.data).all())
        self.assertGreaterEqual(float(ket_qua.data.min()), 0.0)
        self.assertLessEqual(float(ket_qua.data.max()), 1.0)

    def test_forward_ho_tro_lo_va_khac_kich_thuoc(self):
        for hinh_dang in ((2, 3, 32, 32), (1, 3, 24, 40), (1, 3, 16, 16)):
            with self.subTest(shape=hinh_dang):
                anh = Tensor(np.random.default_rng(3).random(hinh_dang).astype(np.float32))
                ket_qua = self.mo_hinh.forward(anh)
                self.assertEqual(ket_qua.shape, hinh_dang)

    def test_forward_tu_choi_khong_hop_le_dau_vao(self):
        with self.assertRaises(ValueError):
            self.mo_hinh.forward(np.zeros((3, 16, 16), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.mo_hinh.forward(np.zeros((1, 1, 16, 16), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.mo_hinh.forward(np.full((1, 3, 16, 16), np.nan, dtype=np.float32))

    def test_giong_hat_giong_mo_hinh_co_giong_forward_dau_ra(self):
        anh = np.random.default_rng(5).random((1, 3, 24, 24)).astype(np.float32)
        dau_tien = HKRNet(CauHinhHkrnet(seed=99)).forward(anh)
        thu_hai = HKRNet(CauHinhHkrnet(seed=99)).forward(anh)
        np.testing.assert_array_equal(dau_tien.data, thu_hai.data)

    def test_mat_na_nhan_biet_forward_chap_nhan_mat_na(self):
        mo_hinh = HKRNet(CauHinhHkrnet(nhan_biet_mat_na=True, seed=4))
        anh = np.random.default_rng(6).random((1, 3, 24, 24)).astype(np.float32)
        mat_na = np.zeros((1, 1, 24, 24), dtype=np.float32)
        mat_na[:, :, 8:12, 8:12] = 1.0
        ket_qua = mo_hinh.forward(anh, mat_na=mat_na)
        self.assertEqual(ket_qua.shape, anh.shape)
        with self.assertRaises(ValueError):
            mo_hinh.forward(anh)
        with self.assertRaises(ValueError):
            mo_hinh.forward(anh, mat_na=np.zeros((1, 3, 24, 24), dtype=np.float32))

    def test_mo_hinh_tom_tat_bao_cao_thuc_forward_thong_ke(self):
        tom_tat = tom_tat_mo_hinh(self.mo_hinh, hinh_dang_dau_vao=(1, 3, 32, 32))
        self.assertEqual(tom_tat["input_shape"], (1, 3, 32, 32))
        self.assertEqual(tom_tat["output_shape"], (1, 3, 32, 32))
        self.assertGreater(tom_tat["estimated_flops"], 0)
        self.assertGreater(tom_tat["estimated_memory_bytes"], 0)
        self.assertEqual(tom_tat["engine"], "numpy-from-scratch")


class KiemThuGradientHkrnet(unittest.TestCase):
    def setUp(self):
        self.cau_hinh = CauHinhHkrnet(
            cac_kenh_co_so=4,
            cac_muc_do=1,
            cac_khoi_bo_ma_hoa=(0,),
            cac_khoi_bo_giai_ma=(0,),
            cac_khoi_nut_that=0,
            dung_chu_y=False,
            ti_le_phan_du=0.1,
            seed=1,
        )
        self.anh = np.random.default_rng(11).random((1, 3, 8, 8)).astype(np.float32)

    def _gia_tri_mat_mat(self, mo_hinh, anh=None):
        nguon = self.anh if anh is None else anh
        return float(mo_hinh.forward(nguon).mean().data)

    def test_lan_truyen_nguoc_lap_day_huu_han_gradient(self):
        mo_hinh = HKRNet(self.cau_hinh)
        mat_mat = mo_hinh.forward(self.anh).mean()
        mat_mat.backward()
        cac_gradient = [tham_so_don.grad for tham_so_don in mo_hinh.parameters()]
        self.assertTrue(all(gradient is not None for gradient in cac_gradient))
        for gradient in cac_gradient:
            self.assertTrue(np.isfinite(gradient).all())
        self.assertTrue(any(np.any(np.abs(gradient) > 0.0) for gradient in cac_gradient))

    def test_khong_dao_ham_xoa_tich_luy_gradient(self):
        mo_hinh = HKRNet(self.cau_hinh)
        mo_hinh.forward(self.anh).mean().backward()
        self.assertTrue(any(np.any(np.abs(p.grad) > 0.0) for p in mo_hinh.parameters()))
        mo_hinh.zero_grad()
        self.assertTrue(all(np.all(p.grad == 0.0) for p in mo_hinh.parameters()))

    def test_so_gradient_khop_lan_truyen_nguoc(self):
        mo_hinh = HKRNet(self.cau_hinh)
        mat_mat = mo_hinh.forward(self.anh).mean()
        mat_mat.backward()
        tham_so_don = mo_hinh.parameters()[0]
        giai_tich = tham_so_don.grad.copy()
        chi_so = int(np.argmax(np.abs(giai_tich)))
        self.assertGreater(abs(float(giai_tich.flat[chi_so])), 1e-8)
        goc = tham_so_don.data.copy()
        epsilon = 1e-2
        tham_so_don.data.flat[chi_so] = goc.flat[chi_so] + epsilon
        cong = self._gia_tri_mat_mat(mo_hinh)
        tham_so_don.data.flat[chi_so] = goc.flat[chi_so] - epsilon
        tru = self._gia_tri_mat_mat(mo_hinh)
        tham_so_don.data[...] = goc
        so = (cong - tru) / (2.0 * epsilon)
        self.assertAlmostEqual(float(giai_tich.flat[chi_so]), so, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
