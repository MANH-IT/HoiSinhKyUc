"""Diem vao Streamlit (run.bat chay file nay): dieu huong giua cac trang.

Dung st.navigation de dat nhan co dau tren sidebar; khi da goi st.navigation,
Streamlit bo qua che do tu dong doc thu muc pages/.
  - Trang chinh: giao dien phuc che day du (app/trang_chinh.py)
  - Phuc che 7 buoc (khong AI): app/pages/1_Phục_chế_7_bước.py
"""

from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent

navigation = st.navigation([
    st.Page(APP_DIR / "trang_chinh.py", title="Trang chính", default=True),
    st.Page(APP_DIR / "pages" / "1_Phục_chế_7_bước.py", title="Phục chế 7 bước",
            url_path="Phục_chế_7_bước"),
])
navigation.run()
