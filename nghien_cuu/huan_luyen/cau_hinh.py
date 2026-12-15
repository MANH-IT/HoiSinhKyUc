"""Configuration objects for the Phase 4 CPU training engine."""

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional


def _thuc_huu_han(gia_tri: Any, ten: str) -> float:
    ket_qua = float(gia_tri)
    if ket_qua != ket_qua or ket_qua in (float("inf"), float("-inf")):
        raise ValueError(f"{ten} phai huu han")
    return ket_qua


def _nguyen_duong(gia_tri: Any, ten: str) -> int:
    ket_qua = int(gia_tri)
    if ket_qua <= 0:
        raise ValueError(f"{ten} phai lon hon 0")
    return ket_qua


def _cac_khoa_da_biet(cls, du_lieu: Dict[str, Any]) -> None:
    cho_phep = {phan_tu.name for phan_tu in fields(cls)}
    khong_ro = sorted(set(du_lieu) - cho_phep)
    if khong_ro:
        raise ValueError(f"trường cấu hình không hợp lệ: {khong_ro}")


@dataclass(frozen=True)
class CauHinhMatMat:
    """Weights for L1/MSE reconstruction and masked/unmasked regions.

    Mask convention follows Phase 2: 0 is intact, 1 is damaged after
    normalisation from the original 0/255 mask.
    """

    trong_so_l1: float = 1.0
    trong_so_mse: float = 0.0
    trong_so_co_mat_na: float = 1.0
    trong_so_khong_mat_na: float = 0.0
    nguong_hu_hai: float = 0.5

    def __post_init__(self) -> None:
        l1 = _thuc_huu_han(self.trong_so_l1, "l1_weight")
        mse = _thuc_huu_han(self.trong_so_mse, "mse_weight")
        co_mat_na = _thuc_huu_han(self.trong_so_co_mat_na, "masked_weight")
        khong_mat_na = _thuc_huu_han(self.trong_so_khong_mat_na, "unmasked_weight")
        nguong = _thuc_huu_han(self.nguong_hu_hai, "damage_threshold")
        if l1 < 0.0 or mse < 0.0 or l1 + mse <= 0.0:
            raise ValueError("tổng l1_weight va mse_weight phai lon hon 0")
        if co_mat_na < 0.0 or khong_mat_na < 0.0 or co_mat_na + khong_mat_na <= 0.0:
            raise ValueError("tổng masked_weight va unmasked_weight phai lon hon 0")
        if not 0.0 < nguong <= 1.0:
            raise ValueError("damage_threshold phai nam trong (0, 1]")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, du_lieu: Dict[str, Any]) -> "CauHinhMatMat":
        du_lieu_goi = dict(du_lieu or {})
        _cac_khoa_da_biet(cls, du_lieu_goi)
        return cls(**du_lieu_goi)


@dataclass(frozen=True)
class CauHinhBoToiUu:
    """Optimizer choice and hyperparameters."""

    name: str = "adam"
    ti_le_hoc: float = 1e-3
    dong_luong: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    suy_giam_trong_so: float = 0.0

    def __post_init__(self) -> None:
        if str(self.name).lower() not in ("sgd", "adam"):
            raise ValueError("optimizer phai la sgd hoac adam")
        lr = _thuc_huu_han(self.ti_le_hoc, "learning_rate")
        dong_luong = _thuc_huu_han(self.dong_luong, "momentum")
        beta1 = _thuc_huu_han(self.beta1, "beta1")
        beta2 = _thuc_huu_han(self.beta2, "beta2")
        epsilon = _thuc_huu_han(self.epsilon, "epsilon")
        suy_giam = _thuc_huu_han(self.suy_giam_trong_so, "weight_decay")
        if lr <= 0.0:
            raise ValueError("learning_rate phai lon hon 0")
        if not 0.0 <= dong_luong < 1.0:
            raise ValueError("momentum phai nam trong [0, 1)")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("beta1 va beta2 phai nam trong [0, 1)")
        if epsilon <= 0.0:
            raise ValueError("epsilon phai lon hon 0")
        if suy_giam < 0.0:
            raise ValueError("weight_decay khong duoc am")

    @property
    def ten_da_chuan_hoa(self) -> str:
        return str(self.name).lower()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, du_lieu: Dict[str, Any]) -> "CauHinhBoToiUu":
        du_lieu_goi = dict(du_lieu or {})
        _cac_khoa_da_biet(cls, du_lieu_goi)
        return cls(**du_lieu_goi)


@dataclass(frozen=True)
class CauHinhDuLieu:
    """Manifest reader settings for the Phase 2 dataset layout."""

    root: str = "research_data"
    split: str = "train"
    ten_tep_sieu_du_lieu: str = "metadata/samples.jsonl"
    ten_thu_muc_da_sinh: str = "generated"
    truong_chat_luong_thap: str = "degraded_filename"
    truong_chuan: str = "clean_filename"
    truong_mat_na: str = "mask_filename"
    gioi_han: Optional[int] = None
    yeu_cau_nguon_goc: bool = True

    def __post_init__(self) -> None:
        if not str(self.root).strip():
            raise ValueError("root khong duoc rong")
        if not str(self.split).strip():
            raise ValueError("split khong duoc rong")
        if self.gioi_han is not None:
            _nguyen_duong(self.gioi_han, "limit")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, du_lieu: Dict[str, Any]) -> "CauHinhDuLieu":
        du_lieu_goi = dict(du_lieu or {})
        _cac_khoa_da_biet(cls, du_lieu_goi)
        return cls(**du_lieu_goi)


@dataclass(frozen=True)
class CauHinhHuanLuyen:
    """Explicit, serialisable configuration for one training run."""

    chay_id: str = "phase4-run"
    seed: int = 20261125
    so_ky: int = 1
    kich_thuoc_lo: int = 1
    kich_thuoc_manh: int = 32
    so_buoc_toi_da: Optional[int] = None
    khoang_diem_luu: int = 10
    khoang_ghi_log: int = 1
    kep_gradient: Optional[float] = None
    manh_co_dinh: bool = False
    thu_muc_diem_luu: str = "research_data/phase4/checkpoints"
    bo_toi_uu: CauHinhBoToiUu = field(default_factory=CauHinhBoToiUu)
    mat_mat: CauHinhMatMat = field(default_factory=CauHinhMatMat)
    data: CauHinhDuLieu = field(default_factory=CauHinhDuLieu)

    def __post_init__(self) -> None:
        if not str(self.chay_id).strip():
            raise ValueError("run_id khong duoc rong")
        if int(self.seed) < 0:
            raise ValueError("seed khong duoc am")
        _nguyen_duong(self.so_ky, "epochs")
        _nguyen_duong(self.kich_thuoc_lo, "batch_size")
        _nguyen_duong(self.kich_thuoc_manh, "patch_size")
        _nguyen_duong(self.khoang_diem_luu, "checkpoint_interval")
        _nguyen_duong(self.khoang_ghi_log, "logging_interval")
        if self.so_buoc_toi_da is not None:
            _nguyen_duong(self.so_buoc_toi_da, "max_steps")
        if self.kep_gradient is not None:
            kep = _thuc_huu_han(self.kep_gradient, "gradient_clip")
            if kep <= 0.0:
                raise ValueError("gradient_clip phai lon hon 0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chay_id": self.chay_id,
            "seed": self.seed,
            "so_ky": self.so_ky,
            "kich_thuoc_lo": self.kich_thuoc_lo,
            "kich_thuoc_manh": self.kich_thuoc_manh,
            "so_buoc_toi_da": self.so_buoc_toi_da,
            "khoang_diem_luu": self.khoang_diem_luu,
            "khoang_ghi_log": self.khoang_ghi_log,
            "kep_gradient": self.kep_gradient,
            "manh_co_dinh": self.manh_co_dinh,
            "thu_muc_diem_luu": self.thu_muc_diem_luu,
            "bo_toi_uu": self.bo_toi_uu.to_dict(),
            "mat_mat": self.mat_mat.to_dict(),
            "data": self.data.to_dict(),
        }

    @classmethod
    def from_dict(cls, du_lieu: Dict[str, Any]) -> "CauHinhHuanLuyen":
        du_lieu_goi = dict(du_lieu or {})
        _cac_khoa_da_biet(cls, du_lieu_goi)
        bo_toi_uu = CauHinhBoToiUu.from_dict(du_lieu_goi.pop("bo_toi_uu", {}))
        mat_mat = CauHinhMatMat.from_dict(du_lieu_goi.pop("mat_mat", {}))
        bo_du_lieu = CauHinhDuLieu.from_dict(du_lieu_goi.pop("data", {}))
        return cls(bo_toi_uu=bo_toi_uu, mat_mat=mat_mat, data=bo_du_lieu, **du_lieu_goi)
