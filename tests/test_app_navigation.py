from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parents[1] / "app"


def test_entry_point_opens_main_page_by_default():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Hồi Sinh Ký Ức"
    assert any("Chọn một ảnh" in i.value for i in at.info)


def test_entry_point_registers_vietnamese_page_titles():
    source = (APP / "streamlit_app.py").read_text(encoding="utf-8")
    assert 'title="Trang chính"' in source and 'title="Phục chế 7 bước"' in source
    for name in ("trang_chinh.py", "pages/1_Phục_chế_7_bước.py"):
        assert (APP / name).exists()


def test_run_bat_still_launches_streamlit_app():
    run_bat = (APP.parent / "run.bat").read_text(encoding="utf-8", errors="ignore")
    assert "app\\streamlit_app.py" in run_bat
