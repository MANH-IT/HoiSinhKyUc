from cau_hinh.thiet_lap import (
    MUOT_SAC_DO_MAC_DINH,
    DO_BAO_HOA_MAU_MAC_DINH,
    CUONG_DO_MAU_MAC_DINH,
    GAMMA_MAC_DINH,
    LAM_NET_MAC_DINH,
    BAN_KINH_LAM_NET_MAC_DINH,
    NGUONG_LAM_NET_MAC_DINH,
    CAN_BANG_TRANG_MAC_DINH,
)
from ma_nguon.cac_quy_tac_mau import CAC_MAU_DAT_SAN, tai_cac_quy_tac, quy_tac_mau_dat_san
from ma_nguon.quy_trinh import CauHinhQuyTrinh


def them_tham_so_xu_ly(bo_phan_tich):
    bo_phan_tich.add_argument(
        "--denoise",
        choices=["none", "median", "nlm", "bilateral"],
        default="median",
        help="Bo loc khu nhieu (bilateral giu chi tiet tot hon)", dest="khu_nhieu",
    )
    bo_phan_tich.add_argument(
        "--denoise-strength",
        type=int,
        default=3,
        help="Kich thuoc median hoac cuong do NLM/bilateral", dest="cuong_do_khu_nhieu",
    )
    bo_phan_tich.add_argument(
        "--dip-backend",
        choices=["opencv", "manual"],
        default="opencv",
        help="Backend xu ly: opencv hoac manual (thuat toan tu cai dat)", dest="phan_xu_ly_dip",
    )
    bo_phan_tich.add_argument(
        "--no-ai",
        action="store_true",
        help="Che do demo: tat moi AI va ep dung backend manual", dest="ai_khong",
    )
    bo_phan_tich.add_argument(
        "--conditional",
        action="store_true",
        help="Tu dieu chinh tham so theo phan tich anh", dest="co_dieu_kien",
    )
    bo_phan_tich.add_argument(
        "--clahe",
        type=float,
        default=2.0,
        help="Cuong do CLAHE, 0 de tat",
    )
    bo_phan_tich.add_argument("--gamma", type=float, default=GAMMA_MAC_DINH)
    bo_phan_tich.add_argument("--inpaint-mask", default=None, dest="mat_na_va_anh")
    bo_phan_tich.add_argument("--inpaint-radius", type=int, default=3, dest="ban_kinh_va_anh")
    bo_phan_tich.add_argument(
        "--inpaint-method",
        choices=["telea", "ns", "fmm_manual", "exemplar", "diffusion"],
        default="telea", dest="phuong_phap_va_anh",
    )
    bo_phan_tich.add_argument("--inpaint-patch-size", type=int, default=9, dest="kich_thuoc_manh_va_anh")
    bo_phan_tich.add_argument("--inpaint-search-radius", type=int, default=15, dest="ban_kinh_tim_kiem_va_anh")
    bo_phan_tich.add_argument("--inpaint-diffusion-iterations", type=int, default=300, dest="so_vong_khuech_tan_va_anh")
    bo_phan_tich.add_argument("--upscale", type=int, choices=[1, 2, 4], default=1, dest="phong_to")
    bo_phan_tich.add_argument("--sharpen", type=float, default=LAM_NET_MAC_DINH, dest="lam_net")
    bo_phan_tich.add_argument(
        "--sharpen-radius",
        type=float,
        default=BAN_KINH_LAM_NET_MAC_DINH,
        help="Ban kinh unsharp mask; nho hon de giam halo", dest="ban_kinh_lam_net",
    )
    bo_phan_tich.add_argument(
        "--sharpen-threshold",
        type=float,
        default=NGUONG_LAM_NET_MAC_DINH,
        help="Nguong chi lam net vung co chi tiet, 0 de tat", dest="nguong_lam_net",
    )
    bo_phan_tich.add_argument(
        "--chroma-smooth",
        type=float,
        default=MUOT_SAC_DO_MAC_DINH,
        help="Lam muot kenh mau sau to mau, 0..1 (0 de tat)", dest="muot_sac_do",
    )
    bo_phan_tich.add_argument(
        "--white-balance",
        type=float,
        default=CAN_BANG_TRANG_MAC_DINH,
        help="Can bang trang nhe sau to mau, 0..1 (0 de tat)", dest="can_bang_trang",
    )
    bo_phan_tich.add_argument("--face-restore", action="store_true", dest="phuc_che_mat")
    bo_phan_tich.add_argument(
        "--face-restore-engine",
        choices=["gfpgan", "codeformer"],
        default="gfpgan",
        help="Bo phuc hoi khuon mat: gfpgan hoac codeformer", dest="bo_may_phuc_che_mat",
    )
    bo_phan_tich.add_argument("--fidelity", type=float, default=0.7, dest="do_trung_thuc")
    bo_phan_tich.add_argument("--colorize", action="store_true", dest="to_mau")
    bo_phan_tich.add_argument(
        "--colorize-engine",
        choices=["caffe", "deoldify"],
        default="caffe",
        help="Bo to mau: caffe (nhe) hoac deoldify (cao cap)", dest="bo_may_to_mau",
    )
    bo_phan_tich.add_argument(
        "--color-strength",
        type=float,
        default=CUONG_DO_MAU_MAC_DINH, dest="cuong_do_mau",
    )
    bo_phan_tich.add_argument(
        "--color-saturation",
        type=float,
        default=DO_BAO_HOA_MAU_MAC_DINH, dest="do_bao_hoa_mau",
    )
    bo_phan_tich.add_argument(
        "--color-rules",
        default=None,
        help="File JSON chua quy tac dieu chinh mau theo vung", dest="cac_quy_tac_mau",
    )
    bo_phan_tich.add_argument(
        "--color-preset",
        choices=sorted(CAC_MAU_DAT_SAN),
        default=None,
        help="Preset mau quan phuc (hoi sinh mau ao linh theo lich su)", dest="mau_dat_san_mau",
    )
    bo_phan_tich.add_argument(
        "--color-preset-mask",
        default=None,
        help="File mask cho preset mau (bo trong de ap dung toan anh)", dest="mat_na_mau_dat_san_mau",
    )
    bo_phan_tich.add_argument(
        "--color-preset-strength",
        type=float,
        default=None,
        help="Ghi de cuong do preset (0..1)", dest="cuong_do_mau_dat_san_mau",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint",
        action="store_true",
        help="Tu phat hien vet xam/rach va vá bang inpainting", dest="va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-dark-threshold",
        type=int,
        default=35,
        help="Nguong phat hien vet toi (0-255)", dest="nguong_toi_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-light-threshold",
        type=int,
        default=235,
        help="Nguong phat hien vet sang (0-255)", dest="nguong_sang_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-dilate",
        type=int,
        default=2,
        help="Gian no mask tu dong", dest="gian_no_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-min-area",
        type=int,
        default=5,
        help="Dien tich toi thieu cua vung khuyet diem", dest="dien_tich_toi_thieu_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-max-area",
        type=int,
        default=0,
        help="Dien tich toi da (0 = tu dong)", dest="dien_tich_toi_da_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-sensitivity",
        type=float,
        default=1.0,
        help="Do nhay phat hien (0.5-2.0)", dest="do_nhay_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-no-adaptive",
        action="store_true",
        help="Tat nguong thich nghi theo vung", dest="thich_nghi_khong_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-no-local-contrast",
        action="store_true",
        help="Tat loc tuong phan cuc bo", dest="tuong_phan_cuc_bo_khong_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-scratch-threshold",
        type=int,
        default=24,
        help="Nguong black-hat cho vet xam", dest="nguong_vet_xuoc_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument(
        "--auto-inpaint-contrast-k",
        type=float,
        default=2.5,
        help="He so do lech chuan cuc bo cho nguong thich nghi", dest="k_tuong_phan_va_anh_tu_dong",
    )
    bo_phan_tich.add_argument("--use-ai-upscale", action="store_true", dest="dung_phong_to_ai")
    bo_phan_tich.add_argument("--gfpgan-model", default=None, dest="mo_hinh_gfpgan")
    bo_phan_tich.add_argument("--codeformer-model", default=None, dest="mo_hinh_codeformer")
    bo_phan_tich.add_argument("--realesrgan-model", default=None, dest="mo_hinh_realesrgan")
    return bo_phan_tich


def cau_hinh_tu_tham_so(tham_so):
    cau_hinh = CauHinhQuyTrinh(
        khu_nhieu=tham_so.khu_nhieu,
        cuong_do_khu_nhieu=tham_so.cuong_do_khu_nhieu,
        phan_xu_ly_dip=tham_so.phan_xu_ly_dip,
        ai_khong=getattr(tham_so, "ai_khong", False),
        co_dieu_kien=tham_so.co_dieu_kien,
        clahe=tham_so.clahe,
        gamma=tham_so.gamma,
        mat_na_va_anh=tham_so.mat_na_va_anh,
        ban_kinh_va_anh=tham_so.ban_kinh_va_anh,
        phuong_phap_va_anh=tham_so.phuong_phap_va_anh,
        kich_thuoc_manh_va_anh=getattr(tham_so, "kich_thuoc_manh_va_anh", 9),
        ban_kinh_tim_kiem_va_anh=getattr(tham_so, "ban_kinh_tim_kiem_va_anh", 15),
        so_vong_khuech_tan_va_anh=getattr(
            tham_so, "so_vong_khuech_tan_va_anh", 300
        ),
        phong_to=tham_so.phong_to,
        lam_net=tham_so.lam_net,
        ban_kinh_lam_net=tham_so.ban_kinh_lam_net,
        nguong_lam_net=tham_so.nguong_lam_net,
        muot_sac_do=tham_so.muot_sac_do,
        can_bang_trang=tham_so.can_bang_trang,
        phuc_che_mat=tham_so.phuc_che_mat,
        bo_may_phuc_che_mat=tham_so.bo_may_phuc_che_mat,
        do_trung_thuc=tham_so.do_trung_thuc,
        to_mau=tham_so.to_mau,
        bo_may_to_mau=tham_so.bo_may_to_mau,
        cuong_do_mau=tham_so.cuong_do_mau,
        do_bao_hoa_mau=tham_so.do_bao_hoa_mau,
        tep_quy_tac_mau=tham_so.cac_quy_tac_mau,
        va_anh_tu_dong=tham_so.va_anh_tu_dong,
        nguong_toi_va_anh_tu_dong=tham_so.nguong_toi_va_anh_tu_dong,
        nguong_sang_va_anh_tu_dong=tham_so.nguong_sang_va_anh_tu_dong,
        gian_no_va_anh_tu_dong=tham_so.gian_no_va_anh_tu_dong,
        dien_tich_toi_thieu_va_anh_tu_dong=tham_so.dien_tich_toi_thieu_va_anh_tu_dong,
        dien_tich_toi_da_va_anh_tu_dong=(tham_so.dien_tich_toi_da_va_anh_tu_dong if tham_so.dien_tich_toi_da_va_anh_tu_dong > 0 else None),
        do_nhay_va_anh_tu_dong=tham_so.do_nhay_va_anh_tu_dong,
        thich_nghi_va_anh_tu_dong=not tham_so.thich_nghi_khong_va_anh_tu_dong,
        tuong_phan_cuc_bo_va_anh_tu_dong=not tham_so.tuong_phan_cuc_bo_khong_va_anh_tu_dong,
        nguong_vet_xuoc_va_anh_tu_dong=tham_so.nguong_vet_xuoc_va_anh_tu_dong,
        k_tuong_phan_va_anh_tu_dong=tham_so.k_tuong_phan_va_anh_tu_dong,
        dung_phong_to_ai=tham_so.dung_phong_to_ai,
    )
    if getattr(tham_so, "mo_hinh_gfpgan", None):
        cau_hinh.mo_hinh_gfpgan = tham_so.mo_hinh_gfpgan
    if getattr(tham_so, "mo_hinh_codeformer", None):
        cau_hinh.mo_hinh_codeformer = tham_so.mo_hinh_codeformer
    if getattr(tham_so, "mo_hinh_realesrgan", None):
        cau_hinh.mo_hinh_realesrgan = tham_so.mo_hinh_realesrgan

    mau_dat_san = getattr(tham_so, "mau_dat_san_mau", None)
    if mau_dat_san:
        cac_quy_tac = list(cau_hinh.cac_quy_tac_mau or [])
        if cau_hinh.tep_quy_tac_mau:
            cac_quy_tac = tai_cac_quy_tac(cau_hinh.tep_quy_tac_mau)
            cau_hinh.tep_quy_tac_mau = None
        cac_quy_tac.append(
            quy_tac_mau_dat_san(
                mau_dat_san,
                mat_na=getattr(tham_so, "mat_na_mau_dat_san_mau", None),
                cuong_do=getattr(tham_so, "cuong_do_mau_dat_san_mau", None),
            )
        )
        cau_hinh.cac_quy_tac_mau = cac_quy_tac

    return cau_hinh
