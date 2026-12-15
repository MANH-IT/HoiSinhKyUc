import numpy as np

from nghien_cuu.mo_hinh.hkr_net.chu_y import ChuYKhongGian
from nghien_cuu.mo_hinh.hkr_net.cac_khoi import TichChap2d, ReluTichChap, KhoiPhanDu
from nghien_cuu.mo_hinh.hkr_net.cau_hinh import CauHinhHkrnet
from nghien_cuu.mo_hinh.hkr_net.loi import MoDun, Tensor, clip, noi, so_luong_cac_tham_so, noi_suy_gan_nhat


class HKRNet(MoDun):
    def __init__(self, cau_hinh=None):
        self.config = cau_hinh if cau_hinh is not None else CauHinhHkrnet()
        bo_sinh_ngau_nhien = np.random.default_rng(self.config.seed)
        cac_kenh = self.config.cac_kenh_moi_muc_do
        nhan = self.config.kich_thuoc_nhan
        phan_dem = nhan // 2

        self.nong = ReluTichChap(self.config.cac_kenh_dau_vao, cac_kenh[0], nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien)
        self.cac_bo_ma_hoa = []
        for muc_do in range(self.config.cac_muc_do):
            cac_lop_mang = [TichChap2d(cac_kenh[muc_do], cac_kenh[muc_do + 1], nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien, buoc_truot=2, phan_dem=phan_dem)]
            for _ in range(self.config.cac_khoi_bo_ma_hoa[muc_do]):
                cac_lop_mang.append(KhoiPhanDu(cac_kenh[muc_do + 1], nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien))
            self.cac_bo_ma_hoa.append(cac_lop_mang)

        self.nut_that = [
            KhoiPhanDu(cac_kenh[-1], nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien)
            for _ in range(self.config.cac_khoi_nut_that)
        ]
        self.chu_y = ChuYKhongGian(cac_kenh[-1], bo_sinh_ngau_nhien=bo_sinh_ngau_nhien) if self.config.dung_chu_y else None

        self.cac_bo_giai_ma = []
        for muc_do in reversed(range(self.config.cac_muc_do)):
            cac_lop_mang = [TichChap2d(cac_kenh[muc_do + 1] + cac_kenh[muc_do], cac_kenh[muc_do], nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien, phan_dem=phan_dem)]
            for _ in range(self.config.cac_khoi_bo_giai_ma[muc_do]):
                cac_lop_mang.append(KhoiPhanDu(cac_kenh[muc_do], nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien))
            self.cac_bo_giai_ma.append(cac_lop_mang)

        self.head = TichChap2d(cac_kenh[0], self.config.cac_kenh_dau_ra, nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien, phan_dem=phan_dem)

    def forward(self, cac_dau_vao, *, mat_na=None):
        anh = cac_dau_vao if isinstance(cac_dau_vao, Tensor) else Tensor(cac_dau_vao)
        if anh.data.ndim != 4 or anh.shape[1] != 3:
            raise ValueError("input phai co dang NCHW voi 3 kenh RGB")
        if anh.shape[2] <= 0 or anh.shape[3] <= 0:
            raise ValueError("chieu cao va chieu rong phai lon hon 0")
        if not np.isfinite(anh.data).all():
            raise ValueError("input chua NaN hoac Inf")

        if self.config.nhan_biet_mat_na:
            tensor_mat_na = mat_na if isinstance(mat_na, Tensor) else Tensor(mat_na) if mat_na is not None else None
            if tensor_mat_na is None:
                raise ValueError("mask_aware yeu cau mask")
            if tensor_mat_na.shape != (anh.shape[0], 1, anh.shape[2], anh.shape[3]):
                raise ValueError("mask phai co dang NCHW voi 1 kenh")
            nguon = noi((anh, tensor_mat_na), truc=1)
        else:
            if mat_na is not None:
                raise ValueError("model khong bat mask; dat mask_aware=True")
            nguon = anh

        dac_trung = self.nong.forward(nguon)
        cac_bo_qua = [dac_trung]
        for cac_lop_mang in self.cac_bo_ma_hoa:
            for lop_mang in cac_lop_mang:
                dac_trung = lop_mang.forward(dac_trung)
            cac_bo_qua.append(dac_trung)

        for khoi in self.nut_that:
            dac_trung = khoi.forward(dac_trung)
        if self.chu_y is not None:
            dac_trung = self.chu_y.forward(dac_trung)

        for chi_so, cac_lop_mang in enumerate(self.cac_bo_giai_ma):
            muc_do = self.config.cac_muc_do - chi_so - 1
            bo_qua = cac_bo_qua[muc_do]
            dac_trung = noi_suy_gan_nhat(dac_trung, bo_qua.shape[2:])
            dac_trung = noi((dac_trung, bo_qua), truc=1)
            for lop_mang in cac_lop_mang:
                dac_trung = lop_mang.forward(dac_trung)

        phan_du = self.head.forward(dac_trung) * self.config.ti_le_phan_du
        return clip(anh + phan_du, 0.0, 1.0)


def _cac_lop_mang_tich_chap(mo_dun):
    tim_thay = []

    def thu_thap(gia_tri):
        if isinstance(gia_tri, TichChap2d):
            tim_thay.append(gia_tri)
        elif isinstance(gia_tri, MoDun):
            for phan_tu in gia_tri.__dict__.values():
                thu_thap(phan_tu)
        elif isinstance(gia_tri, (list, tuple)):
            for phan_tu in gia_tri:
                thu_thap(phan_tu)
        elif isinstance(gia_tri, dict):
            for phan_tu in gia_tri.values():
                thu_thap(phan_tu)

    for gia_tri in mo_dun.__dict__.values():
        thu_thap(gia_tri)
    return tim_thay


def tom_tat_mo_hinh(mo_hinh, hinh_dang_dau_vao=(1, 3, 64, 64)):
    gia = Tensor(np.zeros(hinh_dang_dau_vao, dtype=np.float32))
    dau_ra = mo_hinh.forward(gia)
    cac_lop_mang_tich_chap = _cac_lop_mang_tich_chap(mo_hinh)
    byte_tham_so = sum(tham_so_don.data.nbytes for tham_so_don in mo_hinh.parameters())
    byte_kich_hoat = sum(lop_mang.byte_kich_hoat() for lop_mang in cac_lop_mang_tich_chap)
    return {
        "input_shape": tuple(hinh_dang_dau_vao),
        "output_shape": dau_ra.shape,
        "parameters": so_luong_cac_tham_so(mo_hinh),
        "trainable_parameters": so_luong_cac_tham_so(mo_hinh),
        "parameter_bytes": byte_tham_so,
        "activation_bytes": byte_kich_hoat,
        "estimated_memory_bytes": byte_tham_so + byte_kich_hoat,
        "estimated_flops": sum(lop_mang.phep_tinh() for lop_mang in cac_lop_mang_tich_chap),
        "conv_layers": len(cac_lop_mang_tich_chap),
        "engine": "numpy-from-scratch",
    }
