import json
import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from nghien_cuu.bo_du_lieu.manifest import ghi_jsonl
from nghien_cuu.mo_hinh.hkr_net.kien_truc import HKRNet
from nghien_cuu.mo_hinh.hkr_net.cau_hinh import CauHinhHkrnet
from nghien_cuu.huan_luyen.diem_luu import (
    LoiToanVenDiemLuu,
    diem_luu_moi_nhat,
    tai_diem_luu,
    phuc_che_bo_sinh_ngau_nhien,
)
from nghien_cuu.huan_luyen.cau_hinh import CauHinhDuLieu, CauHinhMatMat, CauHinhBoToiUu, CauHinhHuanLuyen
from nghien_cuu.huan_luyen.bo_nap_du_lieu import BoDuLieuCap
from nghien_cuu.huan_luyen.dau_van_tay import (
    dung_dau_van_tay_huan_luyen,
    json_chuan,
    gia_tri_ma_bam,
    chuan_hoa_duong_dan,
    dau_van_tay_bo_du_lieu_cap,
)
from nghien_cuu.huan_luyen.bo_huan_luyen import BoHuanLuyen


def ghi_cap(thu_muc_goc, id_mau, *, chia="train", ho_so="v1", cac_phep_toan=None):
    da_sinh = thu_muc_goc / "generated"
    ten_sach = f"clean/{id_mau}.png"
    ten_bi_suy_giam = f"degraded/{id_mau}.png"
    ten_mat_na = f"masks/{id_mau}.png"
    cac_mang = (
        (ten_sach, np.full((8, 8, 3), 100, np.uint8)),
        (ten_bi_suy_giam, np.full((8, 8, 3), 50, np.uint8)),
    )
    for tuong_doi, mang in cac_mang:
        duong_dan = da_sinh / tuong_doi
        duong_dan.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mang).save(duong_dan)
    mat_na = np.zeros((8, 8), np.uint8)
    mat_na[2:4, 2:4] = 255
    duong_dan = da_sinh / ten_mat_na
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mat_na).save(duong_dan)
    return {
        "sample_id": id_mau,
        "source_id": f"src-{id_mau}",
        "license": "test-licence",
        "consent": "granted",
        "split": chia,
        "width": 8,
        "height": 8,
        "profile": ho_so,
        "operations": list(cac_phep_toan or ["denoise"]),
        "created_at": "2026-11-27T00:00:00+00:00",
        "clean_filename": ten_sach,
        "degraded_filename": ten_bi_suy_giam,
        "mask_filename": ten_mat_na,
    }


class BoDuLieuTongHop:
    def __init__(self, so_luong=2, kich_thuoc=8, hat_giong=4):
        bo_sinh_ngau_nhien = np.random.default_rng(hat_giong)
        self.cac_muc = []
        for chi_so in range(so_luong):
            co_so = int(bo_sinh_ngau_nhien.integers(20, 220))
            chuan = np.full((kich_thuoc, kich_thuoc, 3), co_so, np.uint8)
            chat_luong_thap = np.clip(chuan.astype(np.int16) + 15, 0, 255).astype(np.uint8)
            mat_na = np.zeros((kich_thuoc, kich_thuoc), np.uint8)
            mat_na[2:5, 2:6] = 255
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


def cau_hinh_mo_hinh():
    return CauHinhHkrnet(
        cac_kenh_co_so=2,
        cac_muc_do=1,
        cac_khoi_bo_ma_hoa=(0,),
        cac_khoi_bo_giai_ma=(0,),
        cac_khoi_nut_that=0,
        dung_chu_y=False,
        nhan_biet_mat_na=True,
        kich_thuoc_nhan=3,
        seed=7,
    )


class KiemThuDauVanTay(unittest.TestCase):
    def setUp(self):
        self.tam = tempfile.TemporaryDirectory()
        self.thu_muc_goc = Path(self.tam.name)
        self.thu_muc_diem_luu = self.thu_muc_goc / "checkpoints"

    def tearDown(self):
        self.tam.cleanup()

    def cau_hinh_du_lieu(self, **tham_so_khoa):
        cac_mac_dinh = {"root": str(self.thu_muc_goc), "split": "train"}
        cac_mac_dinh.update(tham_so_khoa)
        return CauHinhDuLieu(**cac_mac_dinh)

    def cau_hinh_huan_luyen(self, **tham_so_khoa):
        cac_mac_dinh = {
            "chay_id": "fingerprint-test",
            "seed": 3,
            "so_ky": 1,
            "kich_thuoc_lo": 1,
            "kich_thuoc_manh": 8,
            "so_buoc_toi_da": 2,
            "khoang_diem_luu": 1,
            "manh_co_dinh": True,
            "thu_muc_diem_luu": str(self.thu_muc_diem_luu),
            "bo_toi_uu": CauHinhBoToiUu(name="adam", ti_le_hoc=0.05),
            "mat_mat": CauHinhMatMat(
                trong_so_l1=1.0,
                trong_so_mse=0.0,
                trong_so_co_mat_na=1.0,
                trong_so_khong_mat_na=0.0,
            ),
        }
        cac_mac_dinh.update(tham_so_khoa)
        return CauHinhHuanLuyen(**cac_mac_dinh)

    def ghi_manifest(self, cac_hang):
        ghi_jsonl(self.thu_muc_goc / "metadata" / "samples.jsonl", cac_hang)

    def test_chuan_json_bo_qua_khoa_thu_tu_va_bien_dong_truong(self):
        dau_tien = json_chuan({"b": 1, "a": 2, "created_at": "x"})
        thu_hai = json_chuan({"a": 2, "b": 1, "created_at": "y"})
        self.assertEqual(dau_tien, thu_hai)
        self.assertEqual(gia_tri_ma_bam({"a": 1}), gia_tri_ma_bam({"a": 1, "created_at": "z"}))

    def test_duong_dan_chuan_hoa_la_on_dinh(self):
        self.assertEqual(chuan_hoa_duong_dan("clean\\a.png"), chuan_hoa_duong_dan("clean/a.png"))
        self.assertEqual(chuan_hoa_duong_dan("./clean/a.png"), chuan_hoa_duong_dan("clean/a.png"))
        self.assertEqual(
            chuan_hoa_duong_dan(str(self.thu_muc_goc / "generated" / "clean" / "a.png")),
            chuan_hoa_duong_dan("clean/a.png"),
        )
        self.assertEqual(chuan_hoa_duong_dan("D:/repo/generated/clean/a.png"), "clean/a.png")

    def test_giong_manifest_cho_giong_dau_van_tay_va_noi_dung_thay_doi_no(self):
        hang = ghi_cap(self.thu_muc_goc, "a")
        self.ghi_manifest([hang])
        cau_hinh = self.cau_hinh_du_lieu()
        dau_tien = BoDuLieuCap.from_config(cau_hinh)
        thu_hai = BoDuLieuCap.from_config(cau_hinh)
        self.assertEqual(dau_tien.dau_van_tay(), thu_hai.dau_van_tay())

        sap_lai = {khoa: hang[khoa] for khoa in reversed(list(hang))}
        self.ghi_manifest([sap_lai])
        self.assertEqual(dau_tien.dau_van_tay(), BoDuLieuCap.from_config(cau_hinh).dau_van_tay())

        da_doi = dict(hang, source_id="src-changed")
        self.ghi_manifest([da_doi])
        bo_du_lieu_da_doi = BoDuLieuCap.from_config(cau_hinh)
        self.assertNotEqual(
            dau_tien.dau_van_tay()["dataset_manifest_hash"],
            bo_du_lieu_da_doi.dau_van_tay()["dataset_manifest_hash"],
        )

    def test_chia_va_tien_xu_ly_thay_doi_la_phan_xa(self):
        hang_huan_luyen = ghi_cap(self.thu_muc_goc, "a")
        hang_kiem_dinh = dict(hang_huan_luyen, split="val")
        cau_hinh = self.cau_hinh_du_lieu()
        huan_luyen = dau_van_tay_bo_du_lieu_cap([hang_huan_luyen, hang_kiem_dinh], [hang_huan_luyen], cau_hinh)
        kiem_dinh = dau_van_tay_bo_du_lieu_cap([hang_huan_luyen, hang_kiem_dinh], [hang_kiem_dinh], self.cau_hinh_du_lieu(split="val"))
        self.assertNotEqual(huan_luyen["split_hash"], kiem_dinh["split_hash"])

        da_doi = dict(hang_huan_luyen, profile="v2", operations=["denoise", "sharpen"])
        da_cap_nhat = dau_van_tay_bo_du_lieu_cap([da_doi], [da_doi], cau_hinh)
        self.assertNotEqual(
            huan_luyen["preprocessing_config_hash"],
            da_cap_nhat["preprocessing_config_hash"],
        )

    def test_giong_dau_van_tay_tiep_tuc_thanh_cong(self):
        cau_hinh = self.cau_hinh_huan_luyen()
        bo_du_lieu = BoDuLieuTongHop(hat_giong=11)
        dau_tien = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)

        ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        thong_tin = ban_sao.load(diem_luu)
        self.assertEqual(thong_tin["integrity_status"], "ok")
        du_lieu_goi = json.loads(Path(diem_luu).read_text(encoding="utf-8"))
        self.assertEqual(
            du_lieu_goi["integrity"],
            dung_dau_van_tay_huan_luyen(bo_du_lieu, cau_hinh),
        )

    def test_bo_du_lieu_khong_khop_la_bi_tu_choi_truoc_phuc_che_tham_so(self):
        cau_hinh = self.cau_hinh_huan_luyen()
        bo_du_lieu = BoDuLieuTongHop(hat_giong=11)
        dau_tien = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)
        ky_vong = [tham_so_don.data.copy() for tham_so_don in dau_tien.model.parameters()]

        khac = BoDuLieuTongHop(hat_giong=99)
        ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, khac)
        truoc = [tham_so_don.data.copy() for tham_so_don in ban_sao.model.parameters()]
        with self.assertRaises(LoiToanVenDiemLuu) as nem:
            ban_sao.load(diem_luu)
        self.assertEqual(nem.exception.ly_do, "mismatch")
        for truoc_do, hien_tai in zip(truoc, ban_sao.model.parameters()):
            np.testing.assert_array_equal(truoc_do, hien_tai.data)
        for da_luu, hien_tai in zip(ky_vong, ban_sao.model.parameters()):
            self.assertFalse(np.array_equal(da_luu, hien_tai.data))

    def test_bo_lay_mau_cau_hinh_thay_doi_la_bi_tu_choi(self):
        cau_hinh = self.cau_hinh_huan_luyen()
        bo_du_lieu = BoDuLieuTongHop(hat_giong=11)
        dau_tien = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)

        da_doi = replace(cau_hinh, kich_thuoc_manh=16)
        ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), da_doi, bo_du_lieu)
        with self.assertRaises(LoiToanVenDiemLuu) as nem:
            ban_sao.load(diem_luu)
        self.assertEqual(nem.exception.ly_do, "mismatch")

    def test_cu_diem_luu_khong_co_dau_van_tay_dung_tuong_minh_chinh_sach(self):
        cau_hinh = self.cau_hinh_huan_luyen()
        bo_du_lieu = BoDuLieuTongHop(hat_giong=11)
        dau_tien = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)
        du_lieu_goi = json.loads(Path(diem_luu).read_text(encoding="utf-8"))
        du_lieu_goi.pop("integrity", None)
        Path(diem_luu).write_text(json.dumps(du_lieu_goi), encoding="utf-8")

        with self.assertRaises(LoiToanVenDiemLuu) as nem:
            BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu).load(diem_luu)
        self.assertEqual(nem.exception.ly_do, "missing")

        with warnings.catch_warnings(record=True) as bat_duoc:
            warnings.simplefilter("always")
            ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
            thong_tin = ban_sao.load(diem_luu, chinh_sach_toan_ven="legacy")
        self.assertEqual(thong_tin["integrity_status"], "missing")
        self.assertTrue(any("CHECKPOINT_INTEGRITY_MISSING" in str(phan_tu.message) for phan_tu in bat_duoc))
        for trai, phai in zip(dau_tien.model.parameters(), ban_sao.model.parameters()):
            np.testing.assert_array_equal(trai.data, phai.data)

    def test_cap_bo_du_lieu_luong_qua_bo_huan_luyen_phat_hien_manifest_thay_doi(self):
        hang = ghi_cap(self.thu_muc_goc, "a")
        self.ghi_manifest([hang])
        cau_hinh = self.cau_hinh_huan_luyen(so_buoc_toi_da=1, khoang_diem_luu=1)
        bo_du_lieu = BoDuLieuCap.from_config(self.cau_hinh_du_lieu())
        dau_tien = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)

        du_lieu_goi = json.loads(Path(diem_luu).read_text(encoding="utf-8"))
        self.assertEqual(du_lieu_goi["integrity"]["dataset_kind"], "Phase2PairDataset")
        self.assertEqual(
            du_lieu_goi["integrity"]["dataset_manifest_hash"],
            bo_du_lieu.dau_van_tay()["dataset_manifest_hash"],
        )
        ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        self.assertEqual(ban_sao.load(diem_luu)["integrity_status"], "ok")

        self.ghi_manifest([dict(hang, source_id="src-changed")])
        bo_du_lieu_da_doi = BoDuLieuCap.from_config(self.cau_hinh_du_lieu())
        with self.assertRaises(LoiToanVenDiemLuu) as nem:
            BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu_da_doi).load(diem_luu)
        self.assertEqual(nem.exception.ly_do, "mismatch")

    def test_truc_tiep_luu_tai_giu_trang_thai_va_toan_ven(self):
        cau_hinh = self.cau_hinh_huan_luyen()
        bo_du_lieu = BoDuLieuTongHop(hat_giong=11)
        bo_huan_luyen = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        bo_huan_luyen.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)

        ban_sao = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        thong_tin = tai_diem_luu(
            diem_luu,
            mo_hinh=ban_sao.model,
            bo_toi_uu=ban_sao.bo_toi_uu,
            toan_ven_ky_vong=dung_dau_van_tay_huan_luyen(bo_du_lieu, cau_hinh),
        )
        self.assertEqual(thong_tin["integrity_status"], "ok")
        self.assertEqual(thong_tin["history"], bo_huan_luyen.lich_su)
        self.assertEqual(thong_tin["step"], bo_huan_luyen.buoc_nhay_toan_cuc)
        self.assertEqual(thong_tin["epoch"], bo_huan_luyen.ky)
        for trai, phai in zip(bo_huan_luyen.model.parameters(), ban_sao.model.parameters()):
            np.testing.assert_array_equal(trai.data, phai.data)
        trang_thai_goc = bo_huan_luyen.bo_toi_uu.state_dict()["state"]
        trang_thai_da_phuc_che = ban_sao.bo_toi_uu.state_dict()["state"]
        self.assertEqual(
            [sorted(muc) for muc in trang_thai_da_phuc_che],
            [sorted(muc) for muc in trang_thai_goc],
        )
        bo_sinh_ngau_nhien_da_phuc_che = phuc_che_bo_sinh_ngau_nhien(np.random.default_rng(999), thong_tin["rng_state"])
        np.testing.assert_array_equal(bo_huan_luyen.bo_sinh_ngau_nhien.random(5), bo_sinh_ngau_nhien_da_phuc_che.random(5))

    def test_nghiem_ngat_tiep_tuc_hoi_quy_voi_toan_ven_la_chinh_xac(self):
        cau_hinh = self.cau_hinh_huan_luyen(so_buoc_toi_da=6, khoang_diem_luu=1)
        bo_du_lieu = BoDuLieuTongHop(so_luong=2, kich_thuoc=8, hat_giong=23)
        dau_tien = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        dau_tien.train()
        diem_luu = diem_luu_moi_nhat(self.thu_muc_diem_luu)

        thu_hai = BoHuanLuyen(HKRNet(cau_hinh_mo_hinh()), cau_hinh, bo_du_lieu)
        thong_tin = thu_hai.load(diem_luu)
        self.assertEqual(thong_tin["integrity_status"], "ok")
        self.assertEqual(thong_tin["step"], 6)
        self.assertEqual(thu_hai.lich_su, dau_tien.lich_su)

        cac_chi_so = [0, 1, 0]
        ky_vong = [dau_tien.buoc_nhay_huan_luyen(bo_du_lieu[chi_so]) for chi_so in cac_chi_so]
        thuc_te = [thu_hai.buoc_nhay_huan_luyen(bo_du_lieu[chi_so]) for chi_so in cac_chi_so]
        self.assertEqual(
            [ban_ghi["loss"] for ban_ghi in thuc_te],
            [ban_ghi["loss"] for ban_ghi in ky_vong],
        )
        for trai, phai in zip(dau_tien.model.parameters(), thu_hai.model.parameters()):
            np.testing.assert_array_equal(trai.data, phai.data)
        np.testing.assert_array_equal(dau_tien.bo_sinh_ngau_nhien.random(8), thu_hai.bo_sinh_ngau_nhien.random(8))


if __name__ == "__main__":
    unittest.main()
