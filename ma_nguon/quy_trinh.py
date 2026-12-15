from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cau_hinh.thiet_lap import (
    CAFFEMODEL_TO_MAU,
    PROTOTXT_TO_MAU,
    DIEM_TO_MAU,
    MO_HINH_CODEFORMER,
    MUOT_SAC_DO_MAC_DINH,
    DO_BAO_HOA_MAU_MAC_DINH,
    CUONG_DO_MAU_MAC_DINH,
    GAMMA_MAC_DINH,
    LAM_NET_MAC_DINH,
    BAN_KINH_LAM_NET_MAC_DINH,
    NGUONG_LAM_NET_MAC_DINH,
    CAN_BANG_TRANG_MAC_DINH,
    MO_HINH_GFPGAN,
    MO_HINH_REALESRGAN,
)
from ma_nguon.cac_mo_hinh_ai import (
    BoToMauCaffe,
    BoPhucCheCodeformer,
    BoToMauDeoldify,
    BoPhucCheMat,
    BoPhongToRealesrgan,
)
from ma_nguon.cac_quy_tac_mau import ap_dung_cac_quy_tac_mau, tai_cac_quy_tac
from ma_nguon.va_anh import phat_hien_cac_khuyet_diem, va_anh
from ma_nguon.tien_ich_io import tai_anh, luu_anh, sang_bgr
from ma_nguon.hau_ky import ket_thuc
from ma_nguon.tien_xu_ly import tien_xu_ly, lanczos_phong_to


@dataclass
class CauHinhQuyTrinh:
    khu_nhieu: str = "median"
    cuong_do_khu_nhieu: int = 3
    phan_xu_ly_dip: str = "opencv"
    co_dieu_kien: bool = False
    clahe: float = 2.0
    gamma: float = GAMMA_MAC_DINH
    mat_na_va_anh: str | None = None
    ban_kinh_va_anh: int = 3
    phuong_phap_va_anh: str = "telea"
    kich_thuoc_manh_va_anh: int = 9
    ban_kinh_tim_kiem_va_anh: int = 15
    so_vong_khuech_tan_va_anh: int = 300
    va_anh_tu_dong: bool = False
    nguong_toi_va_anh_tu_dong: int = 35
    nguong_sang_va_anh_tu_dong: int = 235
    gian_no_va_anh_tu_dong: int = 2
    dien_tich_toi_thieu_va_anh_tu_dong: int = 5
    k_tuong_phan_va_anh_tu_dong: float = 2.5
    do_dac_bui_va_anh_tu_dong: float = 0.4
    ti_le_dien_tich_tu_nhien_va_anh_tu_dong: float = 0.02
    dien_tich_toi_da_va_anh_tu_dong: int | None = None
    do_nhay_va_anh_tu_dong: float = 1.0
    thich_nghi_va_anh_tu_dong: bool = True
    tuong_phan_cuc_bo_va_anh_tu_dong: bool = True
    nguong_vet_xuoc_va_anh_tu_dong: int = 12
    nhan_vet_xuoc_va_anh_tu_dong: int = 9
    phong_to: int = 1
    lam_net: float = LAM_NET_MAC_DINH
    ban_kinh_lam_net: float = BAN_KINH_LAM_NET_MAC_DINH
    nguong_lam_net: float = NGUONG_LAM_NET_MAC_DINH
    muot_sac_do: float = MUOT_SAC_DO_MAC_DINH
    can_bang_trang: float = CAN_BANG_TRANG_MAC_DINH
    phuc_che_mat: bool = False
    bo_may_phuc_che_mat: str = "gfpgan"
    do_trung_thuc: float = 0.7
    to_mau: bool = False
    bo_may_to_mau: str = "caffe"
    cuong_do_mau: float = CUONG_DO_MAU_MAC_DINH
    do_bao_hoa_mau: float = DO_BAO_HOA_MAU_MAC_DINH
    cac_quy_tac_mau: list | None = None
    tep_quy_tac_mau: str | None = None
    dung_phong_to_ai: bool = False
    mo_hinh_gfpgan: str = str(MO_HINH_GFPGAN)
    mo_hinh_codeformer: str = str(MO_HINH_CODEFORMER)
    mo_hinh_realesrgan: str = str(MO_HINH_REALESRGAN)
    prototxt_to_mau: str = str(PROTOTXT_TO_MAU)
    caffemodel_to_mau: str = str(CAFFEMODEL_TO_MAU)
    diem_to_mau: str = str(DIEM_TO_MAU)
    ai_khong: bool = False

    def __post_init__(self):
        if not self.ai_khong:
            return
        self.phan_xu_ly_dip = "manual"
        self.phuc_che_mat = False
        self.to_mau = False
        self.dung_phong_to_ai = False
        if self.phuong_phap_va_anh in ("telea", "ns"):
            self.phuong_phap_va_anh = "fmm_manual"


def _cac_tuy_chon_va_anh(cau_hinh):
    cac_tuy_chon = {
        "ban_kinh": cau_hinh.ban_kinh_va_anh,
        "kich_thuoc_manh": cau_hinh.kich_thuoc_manh_va_anh,
        "ban_kinh_tim_kiem": cau_hinh.ban_kinh_tim_kiem_va_anh,
        "so_vong": cau_hinh.so_vong_khuech_tan_va_anh,
    }
    if getattr(cau_hinh, "phan_xu_ly_dip", "opencv") == "manual" and cau_hinh.phuong_phap_va_anh in ("telea", "ns"):
        cac_tuy_chon["phuong_phap"] = "fmm_manual"
    else:
        cac_tuy_chon["phuong_phap"] = cau_hinh.phuong_phap_va_anh
    return cac_tuy_chon


def _dieu_chinh_cau_hinh_co_dieu_kien(cau_hinh, anh):
    from ma_nguon.chat_luong import phan_tich

    cac_chi_so_do = phan_tich(anh)
    ti_le_khuyet_diem = 0.0
    try:
        from ma_nguon.va_anh import phat_hien_cac_khuyet_diem

        mat_na_khuyet_diem = phat_hien_cac_khuyet_diem(
            anh,
            gian_no=0,
            cach_cai_dat=getattr(cau_hinh, "phan_xu_ly_dip", "opencv"),
        )
        ti_le_khuyet_diem = float(np.count_nonzero(mat_na_khuyet_diem) / mat_na_khuyet_diem.size)
    except Exception:
        ti_le_khuyet_diem = 0.0

    do_sang = float(cac_chi_so_do.get("brightness", 128.0))
    tuong_phan = float(cac_chi_so_do.get("contrast", 40.0))
    do_net = float(cac_chi_so_do.get("sharpness", 100.0))
    nhieu = float(cac_chi_so_do.get("noise", 0.0))

    gamma = float(getattr(cau_hinh, "gamma", 1.0))
    clahe = float(getattr(cau_hinh, "clahe", 2.0))
    lam_net = float(getattr(cau_hinh, "lam_net", 0.0))
    khu_nhieu = getattr(cau_hinh, "khu_nhieu", "median")
    cuong_do_khu_nhieu = int(getattr(cau_hinh, "cuong_do_khu_nhieu", 3))
    va_anh_tu_dong = bool(getattr(cau_hinh, "va_anh_tu_dong", False))

    if do_sang < 95.0:
        gamma = max(gamma, 1.12)
        clahe = max(clahe, 2.2)
    if tuong_phan < 35.0:
        clahe = max(clahe, 2.5)
    if do_net < 120.0:
        lam_net = max(lam_net, 0.35)
    if nhieu > 6.0:
        if khu_nhieu == "median":
            cuong_do_khu_nhieu = max(cuong_do_khu_nhieu, 5)
        elif khu_nhieu == "none":
            khu_nhieu = "median"
            cuong_do_khu_nhieu = max(cuong_do_khu_nhieu, 3)
    if ti_le_khuyet_diem > 0.015:
        va_anh_tu_dong = True

    return replace(
        cau_hinh,
        gamma=gamma,
        clahe=clahe,
        lam_net=lam_net,
        khu_nhieu=khu_nhieu,
        cuong_do_khu_nhieu=cuong_do_khu_nhieu,
        va_anh_tu_dong=va_anh_tu_dong,
    ), {
        "brightness": do_sang,
        "contrast": tuong_phan,
        "sharpness": do_net,
        "noise": nhieu,
        "defect_ratio": ti_le_khuyet_diem,
    }


def phuc_che_mang(anh, cau_hinh, mat_na_va_anh=None, tra_ve_cac_buoc=False, co_dieu_kien=None):
    if co_dieu_kien is None:
        co_dieu_kien = bool(getattr(cau_hinh, "co_dieu_kien", False))

    cau_hinh_lam_viec = cau_hinh
    thong_tin_dieu_kien = None
    if co_dieu_kien:
        cau_hinh_lam_viec, thong_tin_dieu_kien = _dieu_chinh_cau_hinh_co_dieu_kien(cau_hinh, anh)

    cac_buoc = {} if tra_ve_cac_buoc else None
    if tra_ve_cac_buoc:
        cac_buoc["input"] = np.asarray(anh).copy()

    cach_cai_dat = getattr(cau_hinh_lam_viec, "phan_xu_ly_dip", "opencv")
    cac_tuy_chon_va_anh = _cac_tuy_chon_va_anh(cau_hinh_lam_viec)

    ket_qua = tien_xu_ly(
        anh,
        phuong_phap_khu_nhieu=cau_hinh_lam_viec.khu_nhieu,
        cuong_do_khu_nhieu=cau_hinh_lam_viec.cuong_do_khu_nhieu,
        kep_clahe=cau_hinh_lam_viec.clahe,
        gamma=cau_hinh_lam_viec.gamma,
        cach_cai_dat=cach_cai_dat,
    )
    if tra_ve_cac_buoc:
        cac_buoc["preprocessed"] = ket_qua.copy()

    if mat_na_va_anh is not None:
        ket_qua = va_anh(ket_qua, mat_na_va_anh, **cac_tuy_chon_va_anh)
        if tra_ve_cac_buoc:
            cac_buoc["inpainted"] = ket_qua.copy()
    elif cau_hinh_lam_viec.mat_na_va_anh:
        mat_na = tai_anh(cau_hinh_lam_viec.mat_na_va_anh, thang_xam=True)
        ket_qua = va_anh(ket_qua, mat_na, **cac_tuy_chon_va_anh)
        if tra_ve_cac_buoc:
            cac_buoc["inpainted"] = ket_qua.copy()
    elif getattr(cau_hinh_lam_viec, "va_anh_tu_dong", False):
        mat_na = phat_hien_cac_khuyet_diem(
            ket_qua,
            nguong_toi=cau_hinh_lam_viec.nguong_toi_va_anh_tu_dong,
            nguong_sang=cau_hinh_lam_viec.nguong_sang_va_anh_tu_dong,
            gian_no=cau_hinh_lam_viec.gian_no_va_anh_tu_dong,
            dien_tich_toi_thieu=cau_hinh_lam_viec.dien_tich_toi_thieu_va_anh_tu_dong,
            dien_tich_toi_da=cau_hinh_lam_viec.dien_tich_toi_da_va_anh_tu_dong,
            do_nhay=cau_hinh_lam_viec.do_nhay_va_anh_tu_dong,
            thich_nghi=cau_hinh_lam_viec.thich_nghi_va_anh_tu_dong,
            tuong_phan_cuc_bo=cau_hinh_lam_viec.tuong_phan_cuc_bo_va_anh_tu_dong,
            nguong_vet_xuoc=cau_hinh_lam_viec.nguong_vet_xuoc_va_anh_tu_dong,
            kich_thuoc_nhan_vet_xuoc=cau_hinh_lam_viec.nhan_vet_xuoc_va_anh_tu_dong,
            k_tuong_phan=cau_hinh_lam_viec.k_tuong_phan_va_anh_tu_dong,
            do_dac_bui=cau_hinh_lam_viec.do_dac_bui_va_anh_tu_dong,
            ti_le_dien_tich_tu_nhien=cau_hinh_lam_viec.ti_le_dien_tich_tu_nhien_va_anh_tu_dong,
            cach_cai_dat=cach_cai_dat,
        )
        ket_qua = va_anh(ket_qua, mat_na, **cac_tuy_chon_va_anh)
        if tra_ve_cac_buoc:
            cac_buoc["inpainted"] = ket_qua.copy()
    elif tra_ve_cac_buoc:
        cac_buoc["inpainted"] = ket_qua.copy()

    if cau_hinh_lam_viec.phuc_che_mat and not getattr(cau_hinh_lam_viec, "ai_khong", False):
        bo_may = (getattr(cau_hinh_lam_viec, "bo_may_phuc_che_mat", "gfpgan") or "gfpgan").lower()
        if bo_may == "codeformer":
            ket_qua = BoPhucCheCodeformer(cau_hinh_lam_viec.mo_hinh_codeformer).phuc_che(
                sang_bgr(ket_qua),
                trong_so_do_trung_thuc=cau_hinh_lam_viec.do_trung_thuc,
            )
        else:
            ket_qua = BoPhucCheMat(cau_hinh_lam_viec.mo_hinh_gfpgan).phuc_che(
                sang_bgr(ket_qua),
                trong_so_do_trung_thuc=cau_hinh_lam_viec.do_trung_thuc,
            )
        if tra_ve_cac_buoc:
            cac_buoc["face_restored"] = ket_qua.copy()
    elif tra_ve_cac_buoc:
        cac_buoc["face_restored"] = ket_qua.copy()

    if cau_hinh_lam_viec.to_mau and not getattr(cau_hinh_lam_viec, "ai_khong", False):
        bo_may = (cau_hinh_lam_viec.bo_may_to_mau or "caffe").lower()
        if bo_may == "deoldify":
            ket_qua = BoToMauDeoldify().to_mau(sang_bgr(ket_qua))
        elif bo_may == "caffe":
            ket_qua = BoToMauCaffe(
                cau_hinh_lam_viec.prototxt_to_mau,
                cau_hinh_lam_viec.caffemodel_to_mau,
                cau_hinh_lam_viec.diem_to_mau,
                cuong_do_mau=cau_hinh_lam_viec.cuong_do_mau,
                do_bao_hoa=cau_hinh_lam_viec.do_bao_hoa_mau,
            ).to_mau(sang_bgr(ket_qua))
        else:
            raise ValueError(
                "Bo to mau khong hop le: "
                f"{cau_hinh_lam_viec.bo_may_to_mau}. Chon 'caffe' hoac 'deoldify'."
            )
        if tra_ve_cac_buoc:
            cac_buoc["colorized"] = ket_qua.copy()
    elif tra_ve_cac_buoc:
        cac_buoc["colorized"] = ket_qua.copy()

    cac_quy_tac = cau_hinh_lam_viec.cac_quy_tac_mau
    if cau_hinh_lam_viec.tep_quy_tac_mau:
        cac_quy_tac = tai_cac_quy_tac(cau_hinh_lam_viec.tep_quy_tac_mau)
    if cac_quy_tac:
        ket_qua = ap_dung_cac_quy_tac_mau(sang_bgr(ket_qua), cac_quy_tac)

    if cau_hinh_lam_viec.phong_to > 1:
        if cau_hinh_lam_viec.dung_phong_to_ai and not getattr(cau_hinh_lam_viec, "ai_khong", False):
            ket_qua = BoPhongToRealesrgan(cau_hinh_lam_viec.mo_hinh_realesrgan).phong_to(
                sang_bgr(ket_qua),
                ti_le_ra=cau_hinh_lam_viec.phong_to,
            )
        else:
            ket_qua = lanczos_phong_to(ket_qua, ti_le=cau_hinh_lam_viec.phong_to)
        if tra_ve_cac_buoc:
            cac_buoc["upscaled"] = ket_qua.copy()
    elif tra_ve_cac_buoc:
        cac_buoc["upscaled"] = ket_qua.copy()

    da_xong = ket_thuc(
        ket_qua,
        lam_net=cau_hinh_lam_viec.lam_net,
        ban_kinh_lam_net=cau_hinh_lam_viec.ban_kinh_lam_net,
        nguong_lam_net=cau_hinh_lam_viec.nguong_lam_net,
        muot_sac_do=cau_hinh_lam_viec.muot_sac_do if cau_hinh_lam_viec.to_mau else 0.0,
        can_bang_trang=cau_hinh_lam_viec.can_bang_trang,
    )
    if tra_ve_cac_buoc:
        cac_buoc["finished"] = da_xong.copy()
        if thong_tin_dieu_kien is not None:
            cac_buoc["condition_info"] = thong_tin_dieu_kien
        return cac_buoc
    return da_xong


def phuc_che_anh(
    duong_dan_dau_vao,
    duong_dan_dau_ra,
    cau_hinh,
    dpi=0,
    ghi_sieu_du_lieu=False,
    trang_thai_sieu_du_lieu="draft",
    ho_so_icc=None,
    thu_muc_cac_buoc=None,
):
    anh = tai_anh(duong_dan_dau_vao)
    if thu_muc_cac_buoc:
        from pathlib import Path

        cac_buoc = phuc_che_mang(anh, cau_hinh, tra_ve_cac_buoc=True)
        ket_qua = cac_buoc["finished"]
        thu_muc_buoc = Path(thu_muc_cac_buoc)
        thu_muc_buoc.mkdir(parents=True, exist_ok=True)
        for ten, gia_tri in cac_buoc.items():
            if ten == "condition_info":
                continue
            luu_anh(thu_muc_buoc / f"{ten}.png", gia_tri)
    else:
        ket_qua = phuc_che_mang(anh, cau_hinh)

    if (dpi and dpi > 0) or ho_so_icc:
        from ma_nguon.xuat import luu_in_an

        luu_in_an(
            duong_dan_dau_ra,
            ket_qua,
            dpi=dpi if dpi and dpi > 0 else 300,
            ho_so_icc=ho_so_icc,
        )
    else:
        luu_anh(duong_dan_dau_ra, ket_qua)

    if ghi_sieu_du_lieu:
        from ma_nguon.sieu_du_lieu import dung_ban_ghi, ghi_tep_kem
        from ma_nguon.chat_luong import phan_tich

        ban_ghi = dung_ban_ghi(
            duong_dan_dau_vao,
            duong_dan_dau_ra,
            cau_hinh,
            trang_thai=trang_thai_sieu_du_lieu,
            cac_chi_so_do={"before": phan_tich(anh), "after": phan_tich(ket_qua)},
        )
        ghi_tep_kem(duong_dan_dau_ra, ban_ghi)
    return ket_qua
