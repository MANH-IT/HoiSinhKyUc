import json
from datetime import datetime, timezone
from pathlib import Path

from nghien_cuu.bo_du_lieu.cau_hinh import (
    PHIEN_BAN_BO_MAY,
    PHIEN_BAN_PILLOW,
    CAC_TRUONG_MAU_BAT_BUOC,
)


def ghi_json(duong_dan, du_lieu):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duong_dan.write_text(
        json.dumps(du_lieu, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return duong_dan


def doc_json(duong_dan):
    return json.loads(Path(duong_dan).read_text(encoding="utf-8"))


def ghi_jsonl(duong_dan, cac_hang):
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    cac_dong = [json.dumps(hang, ensure_ascii=False) for hang in cac_hang]
    duong_dan.write_text("\n".join(cac_dong) + ("\n" if cac_dong else ""), encoding="utf-8")
    return duong_dan


def doc_jsonl(duong_dan):
    van_ban = Path(duong_dan).read_text(encoding="utf-8")
    return [json.loads(dong) for dong in van_ban.splitlines() if dong.strip()]


def bay_gio_utc():
    return datetime.now(timezone.utc).isoformat()


def tao_sieu_du_lieu_mau(
    nguon,
    *,
    id_mau,
    hat_giong,
    ho_so,
    cac_phep_toan,
    ten_tep_sach,
    ten_tep_bi_suy_giam,
    ten_tep_mat_na=None,
    chieu_rong=None,
    chieu_cao=None,
    che_do=None,
):
    sieu_du_lieu = {
        "sample_id": id_mau,
        "source_id": nguon["source_id"],
        "dataset_source": nguon.get("dataset_source", "unknown"),
        "license": nguon.get("license", "unknown"),
        "consent": nguon.get("consent", "unknown"),
        "source_filename": nguon["relative_path"],
        "width": int(chieu_rong if chieu_rong is not None else nguon["width"]),
        "height": int(chieu_cao if chieu_cao is not None else nguon["height"]),
        "mode": che_do if che_do is not None else nguon["mode"],
        "seed": int(hat_giong),
        "profile": ho_so,
        "operations": cac_phep_toan,
        "clean_filename": ten_tep_sach,
        "degraded_filename": ten_tep_bi_suy_giam,
        "mask_filename": ten_tep_mat_na,
        "engine_version": PHIEN_BAN_BO_MAY,
        "pillow_version": PHIEN_BAN_PILLOW,
        "created_at": bay_gio_utc(),
    }
    for truong in CAC_TRUONG_MAU_BAT_BUOC:
        if truong not in sieu_du_lieu:
            raise ValueError(f"metadata thieu truong: {truong}")
    return sieu_du_lieu
