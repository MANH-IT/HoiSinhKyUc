from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "1_Phục_chế_7_bước.py"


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


def _captions(at):
    return [c for image in at.get("image") for c in image.captions]


def test_manual_page_shows_skipped_inpaint_tile_with_continuous_numbering():
    at = AppTest.from_file(str(PAGE), default_timeout=180).run()
    next(cb for cb in at.checkbox if cb.label == "Phóng to x2 IBP").uncheck()
    next(b for b in at.button if b.label == "Dùng ảnh mẫu + nét mẫu").click().run()
    assert not at.exception
    captions = _captions(at)
    assert "4. Vá vùng hỏng (bỏ qua)" in captions
    numbers = [c.split(".")[0].rstrip("ab") for c in captions if c[:1].isdigit()]
    assert sorted(set(int(n) for n in numbers)) == list(range(1, 8))


def test_manual_page_has_drawing_controls_and_uses_applied_drawing():
    import numpy as np
    from src.colorize_manual import scribbles_from_rgba

    at = AppTest.from_file(str(PAGE), default_timeout=180).run()
    next(cb for cb in at.checkbox if cb.label == "Phóng to x2 IBP").uncheck()
    next(b for b in at.button if b.label == "Dùng ảnh mẫu + nét mẫu").click().run()
    assert not at.exception
    labels = {b.label for b in at.button}
    assert {"Da", "Tóc", "Áo", "Nền", "Tô màu với nét đã vẽ", "Xóa nét"} <= labels
    assert at.color_picker[0].value.upper() == "#C8A28A"
    next(b for b in at.button if b.label == "Tóc").click().run()
    assert at.color_picker[0].value.upper() == "#2D2420"

    # Gia lap nguoi dung da ve va bam "To mau voi net da ve" cho anh mau 388x515.
    import hashlib
    from pathlib import Path
    sample = Path(__file__).resolve().parents[1] / "data" / "samples" / "chan_dung_goc.png"
    rgba = np.zeros((515, 388, 4), np.uint8)
    rgba[200:210, 150:250] = [200, 162, 138, 255]
    drawn = scribbles_from_rgba(rgba, (515, 388))
    at.session_state["manual_drawn"] = {
        "image_key": hashlib.sha1(sample.read_bytes()).hexdigest()[:12], "scribbles": drawn}
    at.run()
    assert not at.exception
    assert any("nét vẽ tay (1000 pixel" in i.value for i in at.info)

    next(b for b in at.button if b.label == "Xóa nét").click().run()
    assert not at.exception
    assert "manual_drawn" not in at.session_state
    assert not any("nét vẽ tay" in i.value for i in at.info)
