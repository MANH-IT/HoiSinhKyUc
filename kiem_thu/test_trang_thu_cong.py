from pathlib import Path

import pytest

TestUngDung = pytest.importorskip("streamlit.testing.v1").AppTest

TRANG = Path(__file__).resolve().parents[1] / "giao_dien" / "phuc_che_7_buoc.py"


def test_thu_cong_trang_cho_dau_vao():
    tai = TestUngDung.from_file(str(TRANG), default_timeout=60).run()
    assert not tai.exception
    assert any("Dùng ảnh mẫu" in thong_tin.value for thong_tin in tai.info)
    cac_nhan_ten = {cb.label: cb.value for cb in tai.checkbox}
    assert cac_nhan_ten == {"Khử lưới in FFT": True, "Tự vá vết hỏng": False, "Phóng to x2 IBP": True}


def test_thu_cong_trang_chay_mau_khong_co_phong_to():
    tai = TestUngDung.from_file(str(TRANG), default_timeout=180).run()
    next(cb for cb in tai.checkbox if cb.label == "Phóng to x2 IBP").uncheck()
    next(b for b in tai.button if b.label == "Dùng ảnh mẫu + nét mẫu").click().run()
    assert not tai.exception
    cac_chi_so_do = {m.label: m.value for m in tai.metric}
    assert "Số đỉnh phổ FFT" in cac_chi_so_do
    assert cac_chi_so_do["Kích thước kết quả"] == "388×515"
    assert any(h.value == "Ảnh từng bước" for h in tai.subheader)
    assert len(tai.dataframe) == 1


def _chu_thich(tai):
    return [c for anh in tai.get("image") for c in anh.captions]


def test_thu_cong_trang_hien_da_bo_qua_va_anh_o_luoi_voi_lien_tuc_danh_so():
    tai = TestUngDung.from_file(str(TRANG), default_timeout=180).run()
    next(cb for cb in tai.checkbox if cb.label == "Phóng to x2 IBP").uncheck()
    next(b for b in tai.button if b.label == "Dùng ảnh mẫu + nét mẫu").click().run()
    assert not tai.exception
    chu_thich = _chu_thich(tai)
    assert "4. Vá vùng hỏng (bỏ qua)" in chu_thich
    cac_so = [c.split(".")[0].rstrip("ab") for c in chu_thich if c[:1].isdigit()]
    assert sorted(set(int(n) for n in cac_so)) == list(range(1, 8))


def test_thu_cong_trang_co_ban_ve_dieu_khien_va_dung_da_ap_dung_ban_ve():
    import numpy as np
    from ma_nguon.to_mau_thu_cong import cac_net_ve_tu_rgba

    tai = TestUngDung.from_file(str(TRANG), default_timeout=180).run()
    next(cb for cb in tai.checkbox if cb.label == "Phóng to x2 IBP").uncheck()
    next(b for b in tai.button if b.label == "Dùng ảnh mẫu + nét mẫu").click().run()
    assert not tai.exception
    cac_nhan_ten = {b.label for b in tai.button}
    assert {"Da", "Tóc", "Áo", "Nền", "Tô màu với nét đã vẽ", "Xóa nét"} <= cac_nhan_ten
    assert tai.color_picker[0].value.upper() == "#C8A28A"
    next(b for b in tai.button if b.label == "Tóc").click().run()
    assert tai.color_picker[0].value.upper() == "#2D2420"

    # Gia lap nguoi dung da ve va bam "To mau voi net da ve" cho anh mau 388x515.
    import hashlib
    from pathlib import Path
    mau = Path(__file__).resolve().parents[1] / "data" / "samples" / "chan_dung_goc.png"
    rgba = np.zeros((515, 388, 4), np.uint8)
    rgba[200:210, 150:250] = [200, 162, 138, 255]
    ve_tay = cac_net_ve_tu_rgba(rgba, (515, 388))
    tai.session_state["manual_drawn"] = {
        "image_key": hashlib.sha1(mau.read_bytes()).hexdigest()[:12], "scribbles": ve_tay}
    tai.run()
    assert not tai.exception
    assert any("nét vẽ tay (1000 pixel" in i.value for i in tai.info)

    next(b for b in tai.button if b.label == "Xóa nét").click().run()
    assert not tai.exception
    assert "manual_drawn" not in tai.session_state
    assert not any("nét vẽ tay" in i.value for i in tai.info)
