"""Trang Streamlit: Phuc che 7 buoc khong AI (src.pipeline_manual.restore_manual)."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.io_utils import to_bgr, to_rgb
from src.pipeline_manual import ManualConfig, restore_manual

SAMPLE_IMAGE = PROJECT_ROOT / "data" / "samples" / "chan_dung_goc.png"
SAMPLE_STROKES = PROJECT_ROOT / "config" / "strokes_example.json"

STAGE_LABELS = {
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
SKIPPED_LABELS = {
    "fft": "2. Khử lưới in FFT (bỏ qua)",
    "inpaint": "4. Vá vùng hỏng (bỏ qua)",
    "colorize": "6. Tô màu (bỏ qua: không có nét gợi ý)",
}

st.set_page_config(page_title="Phuc che 7 buoc (khong AI)", page_icon=None, layout="wide")
st.title("Phục chế 7 bước (không AI)")
st.caption(
    "Mọi bước dùng thuật toán tự cài đặt: FFT notch, lọc song phương, FMM Telea, "
    "CLAHE, tô màu Levin 2004, phóng to IBP."
)


def _read_strokes(raw_bytes):
    data = json.loads(raw_bytes.decode("utf-8"))
    return data["strokes"] if isinstance(data, dict) else data


@st.cache_data(show_spinner=False, max_entries=4)
def _run(image_bytes, strokes_json, fft_notch, auto_inpaint, upscale):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    config = ManualConfig(
        fft_notch=fft_notch,
        auto_inpaint=auto_inpaint,
        upscale=upscale,
        strokes=json.loads(strokes_json),
    )
    return restore_manual(image, config)


def _strokes_overlay(base, stages):
    """Ve net goi y len anh xam (sau CLAHE) de nguoi xem thay vi tri net."""
    canvas = to_bgr(base).copy()
    mask = stages["scribble_mask"]
    canvas[mask] = stages["scribbles"][mask]
    return canvas


def _clear_sample():
    st.session_state.manual_use_sample = False


if "manual_use_sample" not in st.session_state:
    st.session_state.manual_use_sample = False

col_img, col_strokes = st.columns(2)
with col_img:
    uploaded = st.file_uploader(
        "Tải lên ảnh chân dung",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        key="manual_image",
        on_change=_clear_sample,
    )
with col_strokes:
    strokes_file = st.file_uploader(
        "File nét màu gợi ý (JSON, tùy chọn)",
        type=["json"],
        key="manual_strokes",
        on_change=_clear_sample,
    )

if st.button("Dùng ảnh mẫu + nét mẫu"):
    st.session_state.manual_use_sample = True

opt1, opt2, opt3 = st.columns(3)
with opt1:
    fft_notch = st.checkbox("Khử lưới in FFT", value=True)
with opt2:
    auto_inpaint = st.checkbox("Tự vá vết hỏng", value=False)
    st.caption("Mask tự động có thể báo nhầm (ví dụ viền tóc, nếp áo).")
with opt3:
    upscale_x2 = st.checkbox("Phóng to x2 IBP", value=True)

if st.session_state.manual_use_sample:
    image_bytes = SAMPLE_IMAGE.read_bytes()
    strokes = _read_strokes(SAMPLE_STROKES.read_bytes())
    st.info(f"Đang dùng ảnh mẫu `{SAMPLE_IMAGE.name}` và nét mẫu `{SAMPLE_STROKES.name}`.")
elif uploaded is not None:
    image_bytes = uploaded.getvalue()
    strokes = []
    if strokes_file is not None:
        try:
            strokes = _read_strokes(strokes_file.getvalue())
        except (ValueError, KeyError) as exc:
            st.error(f"File nét màu không hợp lệ: {exc}")
            st.stop()
else:
    st.info("Tải ảnh lên hoặc bấm **Dùng ảnh mẫu + nét mẫu** để bắt đầu.")
    st.stop()

image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
if image is None:
    st.error("Không đọc được ảnh. Hãy thử định dạng JPG hoặc PNG.")
    st.stop()
if not strokes:
    st.caption("Không có nét màu gợi ý: bỏ qua bước tô màu, kết quả là ảnh xám.")

with st.spinner("Đang phục chế (CPU, có thể mất 10–30 giây)..."):
    result, stages, timing = _run(
        image_bytes, json.dumps(strokes), fft_notch, auto_inpaint, 2 if upscale_x2 else 1
    )

info = stages.get("info", {})
m1, m2, m3 = st.columns(3)
m1.metric("Số đỉnh phổ FFT", info.get("fft_peaks", 0) if fft_notch else "tắt")
m2.metric("Tổng thời gian", f"{sum(timing.values()) / 1000:.1f} s")
m3.metric("Kích thước kết quả", f"{result.shape[1]}×{result.shape[0]}")
if "defect_mask" in stages:
    st.caption(f"Tỉ lệ vùng được vá: {info.get('defect_ratio', 0.0):.2%}")

grid = []
previous = None
for key in ("gray", "fft", "denoise", "inpaint", "enhance"):
    if key in stages:
        previous = stages[key]
        grid.append((STAGE_LABELS[key], previous))
    else:
        grid.append((SKIPPED_LABELS[key], previous))
if "colorize" in stages:
    grid.append((STAGE_LABELS["strokes"], _strokes_overlay(stages["enhance"], stages)))
    grid.append((STAGE_LABELS["colorize"], stages["colorize"]))
else:
    grid.append((SKIPPED_LABELS["colorize"], stages["enhance"]))
grid.append((STAGE_LABELS["result"], result))

st.subheader("Ảnh từng bước")
columns = st.columns(4)
for index, (label, stage_image) in enumerate(grid):
    with columns[index % 4]:
        st.image(to_rgb(np.asarray(stage_image, dtype=np.uint8)), caption=label, width="stretch")

left, right = st.columns([1, 2])
with left:
    st.subheader("Thời gian từng bước")
    table = pd.DataFrame(
        {"Bước": list(timing), "Thời gian (ms)": [round(v, 1) for v in timing.values()]}
    )
    st.dataframe(table, hide_index=True, width="stretch")
with right:
    st.subheader("Kết quả")
    st.image(to_rgb(result), width="stretch")
    success, encoded = cv2.imencode(".png", result)
    if success:
        st.download_button(
            label="Tải kết quả PNG",
            data=encoded.tobytes(),
            file_name="phuc_che_7_buoc.png",
            mime="image/png",
        )

st.warning(
    "Ảnh phục chế cần được gia đình và người có trách nhiệm kiểm tra. "
    "Màu sắc từ nét gợi ý là giả định, không phải màu thật của ảnh gốc."
)
