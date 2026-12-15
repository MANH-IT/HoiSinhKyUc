import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ma_nguon.quy_trinh import CauHinhQuyTrinh


NHAP_TRANG_THAI = "draft"
TRANG_THAI_DA_XEM_XET = "reviewed"
TRANG_THAI_DA_DUYET = "approved"
CAC_TRANG_THAI_HOP_LE = (NHAP_TRANG_THAI, TRANG_THAI_DA_XEM_XET, TRANG_THAI_DA_DUYET)


def tinh_ma_bam(duong_dan, kich_thuoc_manh=1024 * 1024):
    duong_dan = Path(duong_dan)
    if not duong_dan.exists():
        raise FileNotFoundError(f"Khong tim thay file: {duong_dan}")

    ma_bam = hashlib.sha256()
    with duong_dan.open("rb") as xu_ly:
        while True:
            manh = xu_ly.read(kich_thuoc_manh)
            if not manh:
                break
            ma_bam.update(manh)
    return ma_bam.hexdigest()


def duong_dan_tep_kem(duong_dan_dau_ra):
    duong_dan_dau_ra = Path(duong_dan_dau_ra)
    return duong_dan_dau_ra.with_suffix(duong_dan_dau_ra.suffix + ".json")


def cau_hinh_sang_tu_dien(cau_hinh):
    if isinstance(cau_hinh, CauHinhQuyTrinh):
        return {
            "denoise": cau_hinh.khu_nhieu,
            "denoise_strength": cau_hinh.cuong_do_khu_nhieu,
            "dip_backend": getattr(cau_hinh, "phan_xu_ly_dip", "opencv"),
            "conditional": getattr(cau_hinh, "co_dieu_kien", False),
            "clahe": cau_hinh.clahe,
            "gamma": cau_hinh.gamma,
            "inpaint_mask": cau_hinh.mat_na_va_anh,
            "inpaint_radius": cau_hinh.ban_kinh_va_anh,
            "inpaint_method": cau_hinh.phuong_phap_va_anh,
            "upscale": cau_hinh.phong_to,
            "sharpen": cau_hinh.lam_net,
            "sharpen_radius": cau_hinh.ban_kinh_lam_net,
            "sharpen_threshold": cau_hinh.nguong_lam_net,
            "chroma_smooth": cau_hinh.muot_sac_do,
            "white_balance": cau_hinh.can_bang_trang,
            "face_restore": cau_hinh.phuc_che_mat,
            "face_restore_engine": getattr(cau_hinh, "bo_may_phuc_che_mat", "gfpgan"),
            "fidelity": cau_hinh.do_trung_thuc,
            "colorize": cau_hinh.to_mau,
            "colorize_engine": cau_hinh.bo_may_to_mau,
            "color_strength": cau_hinh.cuong_do_mau,
            "color_saturation": cau_hinh.do_bao_hoa_mau,
            "color_rules": cau_hinh.cac_quy_tac_mau,
            "color_rules_file": cau_hinh.tep_quy_tac_mau,
            "use_ai_upscale": cau_hinh.dung_phong_to_ai,
        }
    return dict(cau_hinh)


def dung_ban_ghi(
    duong_dan_dau_vao,
    duong_dan_dau_ra,
    cau_hinh,
    trang_thai=NHAP_TRANG_THAI,
    ghi_chu="",
    nguoi_duyet=None,
    cac_chi_so_do=None,
):
    if trang_thai not in CAC_TRANG_THAI_HOP_LE:
        raise ValueError(f"Trang thai khong hop le: {trang_thai}")

    duong_dan_dau_vao = Path(duong_dan_dau_vao)
    duong_dan_dau_ra = Path(duong_dan_dau_ra)
    ban_ghi = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(duong_dan_dau_vao),
            "sha256": tinh_ma_bam(duong_dan_dau_vao),
            "size_bytes": duong_dan_dau_vao.stat().st_size,
        },
        "output": {
            "path": str(duong_dan_dau_ra),
            "format": duong_dan_dau_ra.suffix.lower().lstrip(".") or "png",
        },
        "pipeline": cau_hinh_sang_tu_dien(cau_hinh),
        "review": {
            "status": trang_thai,
            "reviewer": nguoi_duyet,
            "notes": ghi_chu,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    if cac_chi_so_do is not None:
        ban_ghi["metrics"] = cac_chi_so_do
    return ban_ghi


def ghi_tep_kem(duong_dan_dau_ra, ban_ghi):
    duong_dan = duong_dan_tep_kem(duong_dan_dau_ra)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duong_dan.write_text(
        json.dumps(ban_ghi, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return duong_dan


def doc_tep_kem(duong_dan_dau_ra):
    duong_dan = duong_dan_tep_kem(duong_dan_dau_ra)
    if not duong_dan.exists():
        return None
    return json.loads(duong_dan.read_text(encoding="utf-8"))


def cap_nhat_trang_thai(duong_dan_dau_ra, trang_thai, nguoi_duyet=None, ghi_chu=None):
    if trang_thai not in CAC_TRANG_THAI_HOP_LE:
        raise ValueError(f"Trang thai khong hop le: {trang_thai}")

    ban_ghi = doc_tep_kem(duong_dan_dau_ra)
    if ban_ghi is None:
        raise FileNotFoundError(
            f"Khong tim thay sidecar metadata: {duong_dan_tep_kem(duong_dan_dau_ra)}"
        )

    ban_ghi.setdefault("review", {})
    ban_ghi["review"]["status"] = trang_thai
    if nguoi_duyet is not None:
        ban_ghi["review"]["reviewer"] = nguoi_duyet
    if ghi_chu is not None:
        ban_ghi["review"]["notes"] = ghi_chu
    ban_ghi["review"]["updated_at"] = datetime.now(timezone.utc).isoformat()
    ghi_tep_kem(duong_dan_dau_ra, ban_ghi)
    return ban_ghi


def xac_minh_nguon(ban_ghi, duong_dan_dau_vao):
    if ban_ghi is None:
        return False
    try:
        return tinh_ma_bam(duong_dan_dau_vao) == ban_ghi["source"]["sha256"]
    except (FileNotFoundError, KeyError):
        return False


def cho_xu_ly_danh_sach(thu_muc):
    thu_muc = Path(thu_muc)
    if not thu_muc.exists():
        return []
    cho_xu_ly = []
    for tep_kem in thu_muc.rglob("*.json"):
        if not tep_kem.name.endswith(".json"):
            continue
        # Only sidecars that sit next to an output image.
        anh = tep_kem.with_suffix("")
        if anh.suffix.lower() not in {".png", ".tif", ".tiff", ".jpg", ".jpeg"}:
            continue
        try:
            ban_ghi = json.loads(tep_kem.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        trang_thai = ban_ghi.get("review", {}).get("status")
        if trang_thai in (NHAP_TRANG_THAI, TRANG_THAI_DA_XEM_XET):
            cho_xu_ly.append((anh, trang_thai))
    return cho_xu_ly
