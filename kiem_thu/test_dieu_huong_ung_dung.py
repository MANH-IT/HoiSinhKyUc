from pathlib import Path

import pytest

TestUngDung = pytest.importorskip("streamlit.testing.v1").AppTest

UNG_DUNG = Path(__file__).resolve().parents[1] / "giao_dien"


def test_muc_diem_mo_chinh_trang_theo_mac_dinh():
    tai = TestUngDung.from_file(str(UNG_DUNG / "ung_dung.py"), default_timeout=60).run()
    assert not tai.exception
    assert tai.title[0].value == "Hồi Sinh Ký Ức"
    assert any("Chọn một ảnh" in i.value for i in tai.info)


def test_muc_diem_dang_ky_tieng_viet_trang_tieu_de():
    nguon = (UNG_DUNG / "ung_dung.py").read_text(encoding="utf-8")
    assert 'title="Trang chính"' in nguon and 'title="Phục chế 7 bước"' in nguon
    for ten in ("trang_chinh.py", "phuc_che_7_buoc.py"):
        assert (UNG_DUNG / ten).exists()


def test_chay_bat_van_khoi_chay_streamlit_ung_dung():
    chay_bat = (UNG_DUNG.parent / "chay.bat").read_text(encoding="utf-8", errors="ignore")
    assert "giao_dien\\ung_dung.py" in chay_bat
