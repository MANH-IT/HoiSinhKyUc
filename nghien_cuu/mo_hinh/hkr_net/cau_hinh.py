from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CauHinhHkrnet:
    cac_kenh_co_so: int = 16
    cac_muc_do: int = 2
    cac_khoi_bo_ma_hoa: tuple = (1, 1)
    cac_khoi_bo_giai_ma: tuple = (1, 1)
    cac_khoi_nut_that: int = 2
    dung_chu_y: bool = True
    nhan_biet_mat_na: bool = False
    kich_thuoc_nhan: int = 3
    ti_le_phan_du: float = 1.0
    seed: int = 20261125
    cac_kenh_dau_ra: int = 3

    def __post_init__(self):
        cac_khoi_bo_ma_hoa = tuple(int(gia_tri) for gia_tri in self.cac_khoi_bo_ma_hoa)
        cac_khoi_bo_giai_ma = tuple(int(gia_tri) for gia_tri in self.cac_khoi_bo_giai_ma)
        object.__setattr__(self, "encoder_blocks", cac_khoi_bo_ma_hoa)
        object.__setattr__(self, "decoder_blocks", cac_khoi_bo_giai_ma)
        if int(self.cac_kenh_co_so) <= 0:
            raise ValueError("base_channels phai lon hon 0")
        if int(self.cac_muc_do) < 0 or int(self.cac_muc_do) > 3:
            raise ValueError("levels phai nam trong [0, 3]")
        if len(cac_khoi_bo_ma_hoa) != self.cac_muc_do or len(cac_khoi_bo_giai_ma) != self.cac_muc_do:
            raise ValueError("encoder_blocks va decoder_blocks phai co do dai bang levels")
        if any(gia_tri < 0 for gia_tri in cac_khoi_bo_ma_hoa + cac_khoi_bo_giai_ma):
            raise ValueError("so block khong duoc am")
        if int(self.cac_khoi_nut_that) < 0:
            raise ValueError("bottleneck_blocks khong duoc am")
        if int(self.kich_thuoc_nhan) < 1 or int(self.kich_thuoc_nhan) % 2 == 0:
            raise ValueError("kernel_size phai le va lon hon 0")
        if not isfinite(float(self.ti_le_phan_du)) or float(self.ti_le_phan_du) <= 0.0:
            raise ValueError("residual_scale phai huu han va lon hon 0")
        if int(self.seed) < 0:
            raise ValueError("seed khong duoc am")
        if int(self.cac_kenh_dau_ra) <= 0:
            raise ValueError("output_channels phai lon hon 0")

    @property
    def cac_kenh_dau_vao(self):
        return 4 if self.nhan_biet_mat_na else 3

    @property
    def cac_kenh_moi_muc_do(self):
        return tuple(self.cac_kenh_co_so * (2 ** muc_do) for muc_do in range(self.cac_muc_do + 1))

    def to_dict(self):
        return {
            "cac_kenh_co_so": self.cac_kenh_co_so,
            "cac_muc_do": self.cac_muc_do,
            "encoder_blocks": list(self.cac_khoi_bo_ma_hoa),
            "decoder_blocks": list(self.cac_khoi_bo_giai_ma),
            "cac_khoi_nut_that": self.cac_khoi_nut_that,
            "dung_chu_y": self.dung_chu_y,
            "nhan_biet_mat_na": self.nhan_biet_mat_na,
            "kich_thuoc_nhan": self.kich_thuoc_nhan,
            "ti_le_phan_du": self.ti_le_phan_du,
            "seed": self.seed,
            "cac_kenh_dau_ra": self.cac_kenh_dau_ra,
            "input_channels": self.cac_kenh_dau_vao,
        }
