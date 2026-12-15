from nghien_cuu.mo_hinh.hkr_net.cac_khoi import TichChap2d
from nghien_cuu.mo_hinh.hkr_net.loi import MoDun, sigmoid


class ChuYKhongGian(MoDun):
    def __init__(self, cac_kenh, *, bo_sinh_ngau_nhien):
        if cac_kenh <= 0:
            raise ValueError("channels phai lon hon 0")
        self.diem_so = TichChap2d(cac_kenh, 1, kich_thuoc_nhan=1, phan_dem=0, bo_sinh_ngau_nhien=bo_sinh_ngau_nhien)

    def forward(self, tensor):
        cac_trong_so = sigmoid(self.diem_so.forward(tensor))
        return tensor * cac_trong_so
