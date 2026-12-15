from pathlib import Path

import streamlit.components.v1 as components

_THU_MUC_THANH_PHAN = Path(__file__).resolve().parent / "frontend"
_trinh_sua_mat_na = components.declare_component(
    "mask_editor",
    path=str(_THU_MUC_THANH_PHAN),
)


def trinh_sua_mat_na(anh, mat_na=None, kich_thuoc_co_ve=8, khoa=None):
    return _trinh_sua_mat_na(
        anh=anh,
        mat_na=mat_na,
        kich_thuoc_co_ve=int(kich_thuoc_co_ve),
        khoa=khoa,
        default=None,
    )
