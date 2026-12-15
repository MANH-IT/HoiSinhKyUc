"""Diem vao Streamlit (chay.bat chay file nay): dieu huong giua cac trang.

Dung st.navigation de dat nhan co dau tren sidebar trong khi ten file, URL
deu la tieng Viet khong dau.
  - Trang chinh: giao dien phuc che day du (giao_dien/trang_chinh.py)
  - Phuc che 7 buoc (khong AI): giao_dien/phuc_che_7_buoc.py
"""

from pathlib import Path

import streamlit as st

THU_MUC_UNG_DUNG = Path(__file__).resolve().parent

dieu_huong = st.navigation([
    st.Page(THU_MUC_UNG_DUNG / "trang_chinh.py", title="Trang chính", default=True),
    st.Page(THU_MUC_UNG_DUNG / "phuc_che_7_buoc.py", title="Phục chế 7 bước", url_path="phuc_che_7_buoc"),
])
dieu_huong.run()
