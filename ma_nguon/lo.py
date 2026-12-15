import json
from pathlib import Path

from ma_nguon.xuat import luu_in_an
from ma_nguon.tien_ich_io import tai_anh
from ma_nguon.quy_trinh import phuc_che_mang
from ma_nguon.chat_luong import phan_tich

CAC_DUOI_ANH = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

CAC_DUOI_DINH_DANG = {
    "png": ".png",
    "tif": ".tif",
    "jpg": ".jpg",
}


def thu_thap_cac_anh(duong_dan_dau_vao, de_quy=False):
    duong_dan_dau_vao = Path(duong_dan_dau_vao)
    if duong_dan_dau_vao.is_file():
        if duong_dan_dau_vao.suffix.lower() in CAC_DUOI_ANH:
            return [duong_dan_dau_vao]
        return []

    if not duong_dan_dau_vao.is_dir():
        raise FileNotFoundError(f"Khong tim thay thu muc anh: {duong_dan_dau_vao}")

    mau_hinh = "**/*" if de_quy else "*"
    return sorted(
        duong_dan
        for duong_dan in duong_dan_dau_vao.glob(mau_hinh)
        if duong_dan.is_file() and duong_dan.suffix.lower() in CAC_DUOI_ANH
    )


def duong_dan_dau_ra_cho(nguon, goc_dau_vao, thu_muc_dau_ra, dinh_dang="png"):
    if dinh_dang not in CAC_DUOI_DINH_DANG:
        raise ValueError(f"Dinh dang khong ho tro: {dinh_dang}")
    duoi = CAC_DUOI_DINH_DANG[dinh_dang]

    nguon = Path(nguon)
    goc_dau_vao = Path(goc_dau_vao)
    if goc_dau_vao.is_dir():
        tuong_doi = nguon.relative_to(goc_dau_vao)
    else:
        tuong_doi = Path(nguon.name)

    return (Path(thu_muc_dau_ra) / tuong_doi).with_suffix(duoi)


def xu_ly_lo(
    cac_anh,
    thu_muc_dau_ra,
    cau_hinh,
    dinh_dang="png",
    dpi=300,
    ho_so_icc=None,
    goc_dau_vao=None,
    bo_qua_san_co=False,
    ghi_sieu_du_lieu=False,
    trang_thai_sieu_du_lieu="draft",
    tren_tien_do=None,
):
    cac_ket_qua = []
    for chi_so, nguon in enumerate(cac_anh, start=1):
        nguon = Path(nguon)
        thu_muc_goc = goc_dau_vao if goc_dau_vao is not None else nguon.parent
        muc_tieu = duong_dan_dau_ra_cho(nguon, thu_muc_goc, thu_muc_dau_ra, dinh_dang=dinh_dang)

        if bo_qua_san_co and muc_tieu.exists():
            muc = {
                "input": str(nguon),
                "output": str(muc_tieu),
                "status": "skipped",
                "error": None,
            }
            cac_ket_qua.append(muc)
            if tren_tien_do:
                tren_tien_do(chi_so, len(cac_anh), muc)
            continue

        try:
            anh = tai_anh(nguon)
            truoc = phan_tich(anh)
            da_phuc_che = phuc_che_mang(anh, cau_hinh)
            luu_in_an(muc_tieu, da_phuc_che, dpi=dpi, ho_so_icc=ho_so_icc)
            muc = {
                "input": str(nguon),
                "output": str(muc_tieu),
                "status": "ok",
                "error": None,
                "before": truoc,
                "after": phan_tich(da_phuc_che),
            }
            if ghi_sieu_du_lieu:
                from ma_nguon.sieu_du_lieu import dung_ban_ghi, ghi_tep_kem

                ban_ghi = dung_ban_ghi(
                    nguon,
                    muc_tieu,
                    cau_hinh,
                    trang_thai=trang_thai_sieu_du_lieu,
                    cac_chi_so_do={"before": truoc, "after": phan_tich(da_phuc_che)},
                )
                ghi_tep_kem(muc_tieu, ban_ghi)
        except Exception as exc:
            muc = {
                "input": str(nguon),
                "output": str(muc_tieu),
                "status": "error",
                "error": str(exc),
            }

        cac_ket_qua.append(muc)
        if tren_tien_do:
            tren_tien_do(chi_so, len(cac_anh), muc)

    return cac_ket_qua


def dung_bao_cao(cac_ket_qua):
    ok = sum(1 for muc in cac_ket_qua if muc["status"] == "ok")
    that_bai = sum(1 for muc in cac_ket_qua if muc["status"] == "error")
    da_bo_qua = sum(1 for muc in cac_ket_qua if muc["status"] == "skipped")
    return {
        "count": len(cac_ket_qua),
        "ok": ok,
        "failed": that_bai,
        "skipped": da_bo_qua,
        "results": cac_ket_qua,
    }


def ghi_bao_cao(cac_ket_qua, duong_dan):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    bao_cao = dung_bao_cao(cac_ket_qua)
    duong_dan.write_text(
        json.dumps(bao_cao, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bao_cao
