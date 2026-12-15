"""Trang Streamlit: Phuc che 7 buoc khong AI (ma_nguon.quy_trinh_thu_cong.phuc_che_thu_cong)."""

import hashlib
import json
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from ma_nguon.to_mau_thu_cong import cac_net_ve_tu_rgba
from ma_nguon.bo_loc_thu_cong import sang_xam
from ma_nguon.tien_ich_io import sang_bgr, sang_rgb
from ma_nguon.quy_trinh_thu_cong import CauHinhThuCong, phuc_che_thu_cong

try:
    from streamlit_drawable_canvas import st_canvas
except Exception as exc:  # thu vien chua cai hoac khong tuong thich
    st_canvas = None
    LOI_NHAP_KHUNG_VE = exc

ANH_MAU = GOC_DU_AN / "data" / "samples" / "chan_dung_goc.png"
CAC_NET_MAU = GOC_DU_AN / "cau_hinh" / "net_vi_du.json"
CHIEU_RONG_TOI_DA_KHUNG_VE = 520
# Mau goi y lay tu cau_hinh/net_vi_du.json (da, toc, quan phuc, nen).
CAC_MAU_MAU_DAT_SAN = {"Da": "#C8A28A", "Tóc": "#2D2420", "Áo": "#8C876B", "Nền": "#9E9A92"}

CAC_NHAN_TEN_BUOC = {
    "gray": "1. Ảnh xám",
    "fft": "2. Khử lưới in FFT",
    "denoise": "3. Khử nhiễu song phương",
    "inpaint": "4. Vá vùng hỏng (FMM)",
    "enhance": "5. CLAHE + gamma",
    "strokes": "6a. Nét màu gợi ý",
    "colorize": "6b. Tô màu Levin",
    "result": "7. Kết quả (IBP + làm nét)",
}
# Nhan cho buoc bi tat: o van hien (anh = anh buoc truoc) de day so buoc lien tuc.
CAC_NHAN_TEN_DA_BO_QUA = {
    "fft": "2. Khử lưới in FFT (bỏ qua)",
    "inpaint": "4. Vá vùng hỏng (bỏ qua)",
    "colorize": "6. Tô màu (bỏ qua: không có nét gợi ý)",
}

st.set_page_config(page_title="Phục chế 7 bước (không AI)", page_icon=None, layout="wide")
st.title("Phục chế 7 bước (không AI)")
st.caption(
    "Mọi bước dùng thuật toán tự cài đặt: FFT notch, lọc song phương, FMM Telea, "
    "CLAHE, tô màu Levin 2004, phóng to IBP."
)


def _doc_cac_net(byte_tho):
    du_lieu = json.loads(byte_tho.decode("utf-8"))
    return du_lieu["strokes"] if isinstance(du_lieu, dict) else du_lieu


@st.cache_data(show_spinner=False, max_entries=4)
def _chay(byte_anh, json_net, fft_notch, va_anh_tu_dong, phong_to, cac_net_ve=None):
    image = cv2.imdecode(np.frombuffer(byte_anh, dtype=np.uint8), cv2.IMREAD_COLOR)
    cau_hinh = CauHinhThuCong(
        fft_notch=fft_notch,
        va_anh_tu_dong=va_anh_tu_dong,
        phong_to=phong_to,
        cac_net=json.loads(json_net),
    )
    return phuc_che_thu_cong(image, cau_hinh, cac_net_ve=cac_net_ve)


def _lop_phu_net(co_so, cac_buoc):
    """Ve net goi y len anh xam (sau CLAHE) de nguoi xem thay vi tri net."""
    khung_ve = sang_bgr(co_so).copy()
    mat_na = cac_buoc["scribble_mask"]
    khung_ve[mat_na] = cac_buoc["scribbles"][mat_na]
    return khung_ve


def _xoa_mau():
    st.session_state.manual_use_sample = False


def _dat_mau_net(mau_hex):
    st.session_state.manual_stroke_color = mau_hex


def _xoa_ban_ve():
    # Doi key cua canvas de xoa net tren giao dien, bo net da ap dung.
    st.session_state.manual_canvas_version += 1
    st.session_state.pop("manual_drawn", None)


def _png_xam(anh, chieu_rong, chieu_cao):
    """Anh xam (BT.601 tu cai) lam nen canvas, thu nho bang lay mau gan nhat."""
    xam = sang_xam(image)
    cac_hang = np.minimum((np.arange(chieu_cao) + 0.5) * xam.shape[0] / chieu_cao, xam.shape[0] - 1).astype(int)
    cac_cot = np.minimum((np.arange(chieu_rong) + 0.5) * xam.shape[1] / chieu_rong, xam.shape[1] - 1).astype(int)
    ok, da_ma_hoa = cv2.imencode(".png", xam[cac_hang[:, None], cac_cot[None, :]])
    return da_ma_hoa.tobytes()


def _bang_ban_ve(anh, khoa_anh):
    """Canvas ve net mau len anh xam. Tra ve (scribble_bgr, scribble_mask) da ap dung hoac None."""
    st.subheader("Vẽ nét màu gợi ý")
    if st_canvas is None:
        st.warning(f"Chưa dùng được streamlit-drawable-canvas ({LOI_NHAP_KHUNG_VE}); dùng nét mẫu/JSON.")
        return None
    st.caption(
        "Vẽ vài nét lên vùng da, tóc, áo, nền rồi bấm **Tô màu với nét đã vẽ**. "
        "Không vẽ thì dùng nét mẫu hoặc file JSON như trước."
    )
    cac_cot_mau_dat_san = st.columns(len(CAC_MAU_MAU_DAT_SAN) + 2)
    for cot, (ten, mau_hex) in zip(cac_cot_mau_dat_san, CAC_MAU_MAU_DAT_SAN.items()):
        cot.button(ten, key=f"manual_preset_{ten}", on_click=_dat_mau_net,
                   args=(mau_hex,), width="stretch")
    with cac_cot_mau_dat_san[-2]:
        mau = st.color_picker("Màu nét", key="manual_stroke_color", label_visibility="collapsed")
    with cac_cot_mau_dat_san[-1]:
        chieu_rong_net = st.slider("Độ dày nét", 2, 30, 8, key="manual_stroke_width")

    chieu_cao, chieu_rong = image.shape[:2]
    w_khung_ve = min(CHIEU_RONG_TOI_DA_KHUNG_VE, chieu_rong)
    h_khung_ve = max(1, round(chieu_cao * w_khung_ve / chieu_rong))
    khung_ve = st_canvas(
        stroke_width=chieu_rong_net,
        stroke_color=mau,
        background_image=_png_xam(image, w_khung_ve, h_khung_ve),
        height=h_khung_ve,
        width=w_khung_ve,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"manual_canvas_{khoa_anh}_{st.session_state.manual_canvas_version}",
    )

    ap_dung_cot, xoa_cot, _ = st.columns([2, 1, 3])
    if ap_dung_cot.button("Tô màu với nét đã vẽ", type="primary"):
        rgba = khung_ve.image_data if khung_ve is not None else None
        ve_tay = cac_net_ve_tu_rgba(rgba, image.shape) if rgba is not None else None
        if ve_tay is None or not ve_tay[1].any():
            st.warning("Chưa có nét nào trên canvas.")
        else:
            st.session_state.manual_drawn = {"image_key": khoa_anh, "scribbles": ve_tay}
    xoa_cot.button("Xóa nét", on_click=_xoa_ban_ve)

    da_ap_dung = st.session_state.get("manual_drawn")
    if da_ap_dung and da_ap_dung["image_key"] == khoa_anh:
        return da_ap_dung["scribbles"]
    return None


if "manual_use_sample" not in st.session_state:
    st.session_state.manual_use_sample = False
st.session_state.setdefault("manual_canvas_version", 0)
st.session_state.setdefault("manual_stroke_color", CAC_MAU_MAU_DAT_SAN["Da"])

anh_cot, cac_net_cot = st.columns(2)
with anh_cot:
    da_tai_len = st.file_uploader(
        "Tải lên ảnh chân dung",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        key="manual_image",
        on_change=_xoa_mau,
    )
with cac_net_cot:
    tep_net = st.file_uploader(
        "File nét màu gợi ý (JSON, tùy chọn)",
        type=["json"],
        key="manual_strokes",
        on_change=_xoa_mau,
    )

if st.button("Dùng ảnh mẫu + nét mẫu"):
    st.session_state.manual_use_sample = True

tuy_chon1, tuy_chon2, tuy_chon3 = st.columns(3)
with tuy_chon1:
    fft_notch = st.checkbox("Khử lưới in FFT", value=True)
with tuy_chon2:
    va_anh_tu_dong = st.checkbox("Tự vá vết hỏng", value=False)
    st.caption("Mask tự động có thể báo nhầm (ví dụ viền tóc, nếp áo).")
with tuy_chon3:
    x2_phong_to = st.checkbox("Phóng to x2 IBP", value=True)

if st.session_state.manual_use_sample:
    byte_anh = ANH_MAU.read_bytes()
    cac_net = _doc_cac_net(CAC_NET_MAU.read_bytes())
    st.info(f"Đang dùng ảnh mẫu `{ANH_MAU.name}` và nét mẫu `{CAC_NET_MAU.name}`.")
elif da_tai_len is not None:
    byte_anh = da_tai_len.getvalue()
    cac_net = []
    if tep_net is not None:
        try:
            cac_net = _doc_cac_net(tep_net.getvalue())
        except (ValueError, KeyError) as exc:
            st.error(f"File nét màu không hợp lệ: {exc}")
            st.stop()
else:
    st.info("Tải ảnh lên hoặc bấm **Dùng ảnh mẫu + nét mẫu** để bắt đầu.")
    st.stop()

image = cv2.imdecode(np.frombuffer(byte_anh, dtype=np.uint8), cv2.IMREAD_COLOR)
if image is None:
    st.error("Không đọc được ảnh. Hãy thử định dạng JPG hoặc PNG.")
    st.stop()
ve_tay = _bang_ban_ve(image, hashlib.sha1(byte_anh).hexdigest()[:12])
if ve_tay is not None:
    st.info(f"Tô màu bằng nét vẽ tay ({int(ve_tay[1].sum())} pixel có nét).")
elif not cac_net:
    st.caption("Không có nét màu gợi ý: bỏ qua bước tô màu, kết quả là ảnh xám.")

with st.spinner("Đang phục chế (CPU, khoảng 5–20 giây)..."):
    ket_qua, cac_buoc, thoi_gian = _chay(
        byte_anh, json.dumps(cac_net), fft_notch, va_anh_tu_dong, 2 if x2_phong_to else 1, ve_tay
    )

thong_tin = cac_buoc.get("info", {})
m1, m2, m3 = st.columns(3)
m1.metric("Số đỉnh phổ FFT", thong_tin.get("fft_peaks", 0) if fft_notch else "tắt")
m2.metric("Tổng thời gian", f"{sum(thoi_gian.values()) / 1000:.1f} s")
m3.metric("Kích thước kết quả", f"{ket_qua.shape[1]}×{ket_qua.shape[0]}")
if "defect_mask" in cac_buoc:
    st.caption(f"Tỉ lệ vùng được vá: {thong_tin.get('defect_ratio', 0.0):.2%}")

luoi = []
truoc_do = None
for khoa in ("gray", "fft", "denoise", "inpaint", "enhance"):
    if khoa in cac_buoc:
        truoc_do = cac_buoc[khoa]
        luoi.append((CAC_NHAN_TEN_BUOC[khoa], truoc_do))
    else:
        luoi.append((CAC_NHAN_TEN_DA_BO_QUA[khoa], truoc_do))
if "colorize" in cac_buoc:
    luoi.append((CAC_NHAN_TEN_BUOC["strokes"], _lop_phu_net(cac_buoc["enhance"], cac_buoc)))
    luoi.append((CAC_NHAN_TEN_BUOC["colorize"], cac_buoc["colorize"]))
else:
    luoi.append((CAC_NHAN_TEN_DA_BO_QUA["colorize"], cac_buoc["enhance"]))
luoi.append((CAC_NHAN_TEN_BUOC["result"], ket_qua))

st.subheader("Ảnh từng bước")
cac_cot_luoi = st.columns(4)
for chi_so, (nhan_ten, anh_buoc) in enumerate(luoi):
    with cac_cot_luoi[chi_so % 4]:
        st.image(sang_rgb(np.asarray(anh_buoc, dtype=np.uint8)), caption=nhan_ten, width="stretch")

trai, phai = st.columns([1, 2])
with trai:
    st.subheader("Thời gian từng bước")
    bang = pd.DataFrame(
        {"Bước": list(thoi_gian), "Thời gian (ms)": [round(v, 1) for v in thoi_gian.values()]}
    )
    st.dataframe(bang, hide_index=True, width="stretch")
with phai:
    st.subheader("Kết quả")
    st.image(sang_rgb(ket_qua), width="stretch")
    thanh_cong, da_ma_hoa = cv2.imencode(".png", ket_qua)
    if thanh_cong:
        st.download_button(
            label="Tải kết quả PNG",
            data=da_ma_hoa.tobytes(),
            file_name="phuc_che_7_buoc.png",
            mime="image/png",
        )

st.warning(
    "Ảnh phục chế cần được gia đình và người có trách nhiệm kiểm tra. "
    "Màu sắc từ nét gợi ý là giả định, không phải màu thật của ảnh gốc."
)
