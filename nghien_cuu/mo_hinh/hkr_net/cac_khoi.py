import numpy as np

from nghien_cuu.mo_hinh.hkr_net.loi import MoDun, ThamSo, tich_chap2d, relu


class TichChap2d(MoDun):
    def __init__(self, trong_cac_kenh, cac_kenh_ra, kich_thuoc_nhan=3, *, bo_sinh_ngau_nhien, buoc_truot=1, phan_dem=None, dung_do_lech=True):
        if trong_cac_kenh <= 0 or cac_kenh_ra <= 0:
            raise ValueError("so kenh phai lon hon 0")
        if kich_thuoc_nhan < 1:
            raise ValueError("kernel_size phai lon hon 0")
        self.trong_cac_kenh = int(trong_cac_kenh)
        self.cac_kenh_ra = int(cac_kenh_ra)
        self.kich_thuoc_nhan = int(kich_thuoc_nhan)
        self.stride = int(buoc_truot)
        self.phan_dem = self.kich_thuoc_nhan // 2 if phan_dem is None else int(phan_dem)
        ti_le = np.sqrt(2.0 / (self.trong_cac_kenh * self.kich_thuoc_nhan * self.kich_thuoc_nhan))
        cac_gia_tri = bo_sinh_ngau_nhien.normal(0.0, ti_le, size=(self.cac_kenh_ra, self.trong_cac_kenh, self.kich_thuoc_nhan, self.kich_thuoc_nhan))
        self.trong_so = ThamSo(cac_gia_tri.astype(np.float32))
        self.do_lech = ThamSo(np.zeros(self.cac_kenh_ra, dtype=np.float32)) if dung_do_lech else None
        self.hinh_dang_dau_ra_cuoi = None

    def forward(self, tensor):
        ket_qua = tich_chap2d(
            tensor,
            self.trong_so,
            self.do_lech,
            buoc_truot=self.stride,
            phan_dem=self.phan_dem,
        )
        self.hinh_dang_dau_ra_cuoi = ket_qua.shape
        return ket_qua

    def phep_tinh(self):
        if self.hinh_dang_dau_ra_cuoi is None:
            return 0
        lo, _, chieu_cao, chieu_rong = self.hinh_dang_dau_ra_cuoi
        return 2 * lo * self.cac_kenh_ra * self.trong_cac_kenh * self.kich_thuoc_nhan * self.kich_thuoc_nhan * chieu_cao * chieu_rong

    def byte_kich_hoat(self):
        if self.hinh_dang_dau_ra_cuoi is None:
            return 0
        return int(np.prod(self.hinh_dang_dau_ra_cuoi)) * np.dtype(np.float32).itemsize


class ReluTichChap(MoDun):
    def __init__(self, trong_cac_kenh, cac_kenh_ra, kich_thuoc_nhan=3, *, bo_sinh_ngau_nhien):
        self.tich_chap = TichChap2d(trong_cac_kenh, cac_kenh_ra, kich_thuoc_nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien)

    def forward(self, tensor):
        return relu(self.tich_chap.forward(tensor))


class KhoiPhanDu(MoDun):
    def __init__(self, cac_kenh, kich_thuoc_nhan=3, *, bo_sinh_ngau_nhien):
        self.tich_chap1 = TichChap2d(cac_kenh, cac_kenh, kich_thuoc_nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien)
        self.tich_chap2 = TichChap2d(cac_kenh, cac_kenh, kich_thuoc_nhan, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien)

    def forward(self, tensor):
        phan_du = tensor
        ket_qua = relu(self.tich_chap1.forward(tensor))
        ket_qua = self.tich_chap2.forward(ket_qua)
        return relu(ket_qua + phan_du)
