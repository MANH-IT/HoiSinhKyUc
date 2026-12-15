from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Phuc_che_7_buoc.py"


def test_manual_page_waits_for_input():
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception
    assert any("Dùng ảnh mẫu" in info.value for info in at.info)
    labels = {cb.label: cb.value for cb in at.checkbox}
    assert labels == {"Khử lưới in FFT": True, "Tự vá vết hỏng": False, "Phóng to x2 IBP": True}


def test_manual_page_runs_sample_without_upscale():
    at = AppTest.from_file(str(PAGE), default_timeout=180).run()
    next(cb for cb in at.checkbox if cb.label == "Phóng to x2 IBP").uncheck()
    next(b for b in at.button if b.label == "Dùng ảnh mẫu + nét mẫu").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert "Số đỉnh phổ FFT" in metrics
    assert metrics["Kích thước kết quả"] == "388×515"
    assert any(h.value == "Ảnh từng bước" for h in at.subheader)
    assert len(at.dataframe) == 1
